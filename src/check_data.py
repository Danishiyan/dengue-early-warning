"""Weekly check that the upstream dengue data is still well-formed and not too old.

Downloads the .rda to a temp folder (never touches data/raw), runs it through the same
rda_to_csv conversion used by the pipeline, and reports problems without changing any
tracked file. Meant to run on a schedule (.github/workflows/data-check.yml).

It also compares the source file with the one the live service was trained on (the
dengue_rda_sha256 in the service's /ready provenance). When the source has new data and
passes every check, it sets the `redeploy` output, and the workflow asks Render to rebuild,
which downloads the new data and retrains the model.

If the live service can't be read after several tries, the check can't tell whether a
redeploy is needed. It then sets `live_unknown`, and the workflow ends red instead of green.
"""

import json
import logging
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src.config import load_config
from src.download_data import RAW_URL, download_rda, rda_to_csv
from src.download_weather import FIRST_WAIT_SECONDS, RETRY_STATUSES, wait_seconds
from src.log import setup_logging
from src.provenance import sha256

logger = logging.getLogger(__name__)

CONFIG = load_config()
REQUIRED_COLUMNS = ["year", "week", "start_date", "end_date", "district", "cases"]
EXPECTED_AREAS = 26
MAX_GAP_DAYS = 9
GAP_START_YEAR = 2010
# Incomplete-week guard (from the data-source audit): a week "looks incomplete" when at least
# MIN_AREAS_DROPPED areas report under DROP_RATIO of their own median of the 4 weeks before.
# Since 2010 that happened in 5 of 857 weeks (0.6%), e.g. March 2020 (COVID disruption).
DROP_RATIO = 0.25
MIN_LEVEL = 20  # ignore areas whose recent median is under 20 cases (too small to judge)
MIN_AREAS_DROPPED = 5
SCAN_WEEKS = 12
RECENT_WEEKS = CONFIG["data"]["recent_weeks"]  # the API already skips these newest weeks
MAX_LAG = CONFIG["data"]["max_lag"]  # a forecast reads its own week and this many weeks before it
# Mixed-up-week guard: the areas' usual order (Colombo high, Mannar low, ...) hardly changes from
# week to week. Rank match = correlation between a week's ranking and the ranking of the 4-week
# medians before it: 1 = same order, 0 = unrelated. Of 867 weeks since 2010, the median is 0.90;
# the three weeks with cases in the wrong areas score 0.08 or less, every other week 0.23 or more.
MIN_RANK_MATCH = 0.15
LIVE_URL = CONFIG["deploy"]["live_url"]
READY_TRIES = 5  # waits of 30, 60, 120 and 240 s in between: enough for a sleeping server to wake
WEATHER_END = pd.Timestamp(CONFIG["weather"]["snapshot"]["end"])


def validate(df: pd.DataFrame) -> list[str]:
    """Data-quality problems found in a weekly dengue dataframe, or [] if there are none."""
    problems = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing column(s): {', '.join(missing)}")

    has_dates = "start_date" not in missing and "end_date" not in missing
    if has_dates:
        for col in ["start_date", "end_date"]:
            parsed = pd.to_datetime(df[col], errors="coerce")
            unparsed = parsed.isna() & df[col].notna()
            if unparsed.any():
                problems.append(f"{col}: {int(unparsed.sum())} row(s) do not parse as a date")

    if "cases" not in missing:
        cases = pd.to_numeric(df["cases"], errors="coerce")
        unparsed = cases.isna() & df["cases"].notna()
        non_integer = cases.notna() & (cases != cases.round())
        negative = cases.notna() & (cases < 0)
        if unparsed.any():
            problems.append(f"cases: {int(unparsed.sum())} row(s) are not numbers")
        if non_integer.any():
            problems.append(f"cases: {int(non_integer.sum())} row(s) are not whole numbers")
        if negative.any():
            problems.append(f"cases: {int(negative.sum())} row(s) are negative")

    if "district" not in missing and "start_date" not in missing:
        duplicated = df.duplicated(subset=["district", "start_date"])
        if duplicated.any():
            problems.append(f"{int(duplicated.sum())} duplicate (district, start_date) row(s)")

    if "district" not in missing:
        n_areas = df["district"].nunique()
        if n_areas != EXPECTED_AREAS:
            problems.append(f"{n_areas} area(s) found, expected {EXPECTED_AREAS}")

    if has_dates and "year" not in missing:
        dates = pd.to_datetime(df["start_date"], errors="coerce")
        recent = dates[(df["year"] >= GAP_START_YEAR) & dates.notna()]
        weeks = sorted(recent.unique())
        for prev, curr in zip(weeks, weeks[1:], strict=False):
            gap_days = (pd.Timestamp(curr) - pd.Timestamp(prev)).days
            if gap_days > MAX_GAP_DAYS:
                problems.append(
                    f"gap of {gap_days} days between {pd.Timestamp(prev).date()} and "
                    f"{pd.Timestamp(curr).date()} (reporting weeks, all areas combined)"
                )

    return problems


def incomplete_weeks(df: pd.DataFrame) -> list[pd.Timestamp]:
    """Recent reporting weeks where many areas suddenly report far fewer cases than usual.

    For each area and week, compare the count with that area's median of the 4 weeks before.
    A 75% drop in one area happens naturally now and then; the same drop in at least
    MIN_AREAS_DROPPED areas in one week is the signature of reports that are not complete yet.
    Only the newest SCAN_WEEKS weeks are checked. Returns those weeks' start dates, oldest first.
    """
    counts = df.pivot_table(index="start_date", columns="district", values="cases", aggfunc="sum")
    counts = counts.sort_index()
    level = counts.shift(1).rolling(4).median()
    dropped = (counts < DROP_RATIO * level) & (level >= MIN_LEVEL)
    per_week = dropped.sum(axis=1).iloc[-SCAN_WEEKS:]
    return [pd.Timestamp(week) for week in per_week[per_week >= MIN_AREAS_DROPPED].index]


def weeks_outside_skip(df: pd.DataFrame, flagged: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """Flagged weeks older than the newest RECENT_WEEKS weeks.

    The API never forecasts from the newest RECENT_WEEKS weeks, so an incomplete week there is
    expected. A flagged week before that window would feed straight into today's forecasts.
    """
    weeks = sorted(pd.to_datetime(df["start_date"]).unique())
    if len(weeks) <= RECENT_WEEKS:
        return []  # every week is inside the skip
    first_skipped = pd.Timestamp(weeks[-RECENT_WEEKS])
    return [week for week in flagged if week < first_skipped]


def weather_gap(df: pd.DataFrame, weather_end: pd.Timestamp = WEATHER_END) -> str | None:
    """A problem message when the newest dengue week starts after the weather snapshot ends.

    Retraining then would leave the newest weeks without weather features, so the check
    fails (and blocks the redeploy) until the snapshot is refreshed (docs/DATA.md).
    """
    newest = pd.to_datetime(df["start_date"]).max()
    if newest <= weather_end:
        return None
    return (
        f"newest dengue week {newest.date()} is after the weather snapshot's end "
        f"{weather_end.date()}: refresh the snapshot before redeploying (docs/DATA.md)"
    )


def live_data_hash(url: str = LIVE_URL, get=requests.get, sleep=time.sleep) -> str | None:
    """The dengue_rda_sha256 prefix the live service reports in /ready, or None if unknown.

    The free server may be asleep, so allow a long timeout and try again after temporary
    failures (429, 5xx, no connection). One try was not enough: on 21 Dec 2026 a single 502
    made the check skip its comparison. A wrong address or an odd body is not temporary, so
    that returns None at once. None never triggers a redeploy: that would be a guess.
    """
    for attempt in range(READY_TRIES):
        wait = FIRST_WAIT_SECONDS * 2**attempt
        try:
            response = get(f"{url}/ready", timeout=120)
            if response.status_code not in RETRY_STATUSES:
                response.raise_for_status()
                return response.json()["provenance"]["dengue_rda_sha256"] or None
            problem = f"HTTP {response.status_code}"
            wait = wait_seconds(response, attempt)
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = type(error).__name__
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            logger.warning("Could not read the live service's data hash: %s", error)
            return None

        logger.warning("Live service: %s (try %d of %d)", problem, attempt + 1, READY_TRIES)
        if attempt < READY_TRIES - 1:
            sleep(wait)
    return None


def needs_redeploy(new_hash: str, live_prefix: str | None) -> bool:
    """True when the live service was trained on a different source file.

    /ready shows only the first characters of the hash, so compare by prefix.
    """
    return live_prefix is not None and not new_hash.startswith(live_prefix)


def data_age_weeks(df: pd.DataFrame, today: date) -> int:
    """Whole weeks between the newest reporting week and today."""
    newest = pd.to_datetime(df["start_date"]).max()
    return (pd.Timestamp(today) - newest).days // 7


def weekly_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Cases as a table with one row per reporting week and one column per area, since 2010."""
    recent = df[df["year"] >= GAP_START_YEAR]
    return recent.pivot_table(index="start_date", columns="district", values="cases").sort_index()


def mixed_up_weeks(df: pd.DataFrame) -> list[pd.Timestamp]:
    """Weeks whose cases seem to sit in the wrong areas, oldest first.

    Every count in such a week is a valid number, so validate() can't see the fault. Ranking the
    areas can: a real outbreak raises many areas, but it doesn't turn the whole order around.
    """
    counts = weekly_counts(df)
    usual = counts.shift(1).rolling(4).median()
    rank_match = counts.rank(axis=1).corrwith(usual.rank(axis=1), axis=1)
    return [pd.Timestamp(week) for week in rank_match[rank_match < MIN_RANK_MATCH].index]


def copied_weeks(df: pd.DataFrame) -> list[pd.Timestamp]:
    """Weeks where every area has exactly the same count as the week before, oldest first."""
    counts = weekly_counts(df)
    same = (counts == counts.shift(1)).all(axis=1)
    return [pd.Timestamp(week) for week in same[same].index]


def weeks_used_today(df: pd.DataFrame, flagged: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """Flagged weeks that today's forecasts read: the newest trusted week and its lag weeks."""
    weeks = sorted(pd.to_datetime(df["start_date"]).unique())
    trusted = weeks[: len(weeks) - RECENT_WEEKS]
    used = {pd.Timestamp(week) for week in trusted[-(MAX_LAG + 1) :]}
    return sorted(week for week in set(flagged) if week in used)


def build_summary(
    df: pd.DataFrame,
    problems: list[str],
    age: int,
    old_hash: str | None,
    new_hash: str,
    flagged: list[pd.Timestamp] | None = None,
    live_hash: str | None = None,
    redeploy: bool = False,
    mixed_up: list[pd.Timestamp] | None = None,
    copied: list[pd.Timestamp] | None = None,
) -> str:
    """Markdown summary of the check, for $GITHUB_STEP_SUMMARY or the terminal."""
    hash_changed = (
        "no prior hash on record" if old_hash is None else ("yes" if old_hash != new_hash else "no")
    )
    lines = [
        "# Data check",
        "",
        f"- rows: {len(df)}",
        f"- areas: {df['district'].nunique()}",
        f"- newest week: {pd.to_datetime(df['start_date']).max().date()}",
        f"- age: {age} week(s)",
        f"- hash changed: {hash_changed}",
        f"- incomplete-looking weeks: {format_weeks(flagged or [])}",
        f"- mixed-up weeks (cases in the wrong areas): {format_weeks(mixed_up or [])}",
        f"- copied weeks (same as the week before): {format_weeks(copied or [])}",
        f"- live service data: {live_hash or 'unknown'}",
        f"- redeploy requested: {'yes' if redeploy else 'no'}",
        f"- problems: {len(problems)}",
    ]
    if problems:
        lines.append("")
        lines.extend(f"- {p}" for p in problems)
    return "\n".join(lines) + "\n"


def format_weeks(weeks: list[pd.Timestamp]) -> str:
    """e.g. '2026-08-17, 2026-08-24', or 'none'."""
    return ", ".join(str(week.date()) for week in weeks) or "none"


def write_step_summary(summary: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(summary)
    else:
        print(summary)


def write_github_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{name}={value}\n")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        rda_path = Path(tmp) / "srilanka_weekly_data.rda"
        csv_path = Path(tmp) / "dengue_weekly.csv"
        download_rda(RAW_URL, rda_path)
        df = rda_to_csv(rda_path, csv_path)

        problems = validate(df)
        flagged = incomplete_weeks(df)
        at_risk = weeks_outside_skip(df, flagged)
        if at_risk:
            problems.append(
                f"week(s) {format_weeks(at_risk)} look incomplete but are older than the "
                f"{RECENT_WEEKS}-week skip, so today's forecasts use them"
            )
        mixed_up = mixed_up_weeks(df)
        copied = copied_weeks(df)
        used_today = weeks_used_today(df, mixed_up + copied)
        if used_today:
            problems.append(
                f"week(s) {format_weeks(used_today)} are mixed up or copied, "
                "and today's forecasts use them"
            )
        gap = weather_gap(df)
        if gap:
            problems.append(gap)
        age = data_age_weeks(df, date.today())

        new_hash = sha256(rda_path)
        provenance_path = CONFIG["paths"]["reports"] / "provenance.json"
        old_hash = None
        if provenance_path.exists():
            record = json.loads(provenance_path.read_text(encoding="utf-8"))
            old_hash = record.get("data", {}).get("dengue_rda_sha256")

        live_hash = live_data_hash()
        if live_hash is None:
            write_github_output("live_unknown", "true")
        redeploy = not problems and needs_redeploy(new_hash, live_hash)
        if redeploy:
            write_github_output("redeploy", "true")

        summary = build_summary(
            df,
            problems,
            age,
            old_hash,
            new_hash,
            flagged,
            live_hash,
            redeploy,
            mixed_up,
            copied,
        )
        write_step_summary(summary)

        for problem in problems:
            logger.error("Problem: %s", problem)

        max_age = CONFIG["freshness"]["max_data_age_weeks"]
        if age > max_age:
            print(f"LATE: data is {age} week(s) old, over the {max_age}-week limit")
            write_github_output("late", "true")

        return 1 if problems else 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(main())
