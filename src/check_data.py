"""Check that the dengue data is well-formed and current before the live service uses it.

Downloads the history (.rda) to a temp folder (never touches data/raw) and joins it with the
weekly NDCU table, exactly like the build does. The workflow (.github/workflows/data-check.yml)
runs src.ndcu_update and src.weather_update first, so this checks the newest tables before they
are published.

It also compares the two dengue files with those the live service was trained on (the checksums in
the service's /ready provenance). When one has new data and every check passes, it sets the
`redeploy` output. The workflow then publishes the tables and asks Render to rebuild, which
downloads the new data and retrains the model.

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

from src.combine_data import NDCU, NDCU_CSV, combine
from src.config import load_config
from src.download_data import RAW_URL, download_rda, rda_to_csv
from src.download_weather import FIRST_WAIT_SECONDS, RETRY_STATUSES, WEATHER_CSV, wait_seconds
from src.features import skipped_weeks
from src.log import setup_logging
from src.ndcu_update import TABLE_URL, download, read_table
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
MAX_LAG = CONFIG["data"]["max_lag"]  # a forecast reads its own week and this many weeks before it
# Mixed-up-week guard: the areas' usual order (Colombo high, Mannar low, ...) hardly changes from
# week to week. Rank match = correlation between a week's ranking and the ranking of the 4-week
# medians before it: 1 = same order, 0 = unrelated. Of 867 weeks since 2010, the median is 0.90;
# the three weeks with cases in the wrong areas score 0.08 or less, every other week 0.23 or more.
MIN_RANK_MATCH = 0.15
LIVE_URL = CONFIG["deploy"]["live_url"]
# Waits of 30, 60 and 120 s, then 240 s each: 15.5 minutes for a sleeping server to wake up.
READY_TRIES = 7
READY_TIMEOUT_SECONDS = 120
LONGEST_STEP = 3  # 30 s * 2**3 = 240 s
# The live service retrains when one of these files is new. New weather alone is not enough: it
# changes at every run, but without a new dengue week the forecast week stays the same.
DENGUE_HASHES = ["dengue_rda_sha256", "ndcu_csv_sha256"]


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
    """Flagged weeks that the API doesn't skip.

    The API never forecasts from weeks that are still being reported, so an incomplete week there
    is expected. Any other flagged week would feed straight into today's forecasts.
    """
    skipped = skipped_weeks(df)
    return [week for week in flagged if week not in skipped]


def weather_gap(df: pd.DataFrame, weather_end: pd.Timestamp) -> str | None:
    """A problem message when the weather table doesn't cover the whole newest dengue week.

    Retraining then would leave that week without weather features, so the check fails (and
    blocks the redeploy) until the weather is there.
    """
    newest_end = pd.to_datetime(df["end_date"]).max()
    if newest_end <= weather_end:
        return None
    return (
        f"the newest dengue week ends on {newest_end.date()}, but the weather table ends on "
        f"{weather_end.date()} (docs/DATA.md)"
    )


def live_data_hashes(
    url: str = LIVE_URL, get=requests.get, sleep=time.sleep
) -> dict[str, str] | None:
    """The start of each dengue file's checksum in the live /ready, or None if unknown.

    The free server may be asleep, so allow a long timeout and try again after temporary
    failures (429, 5xx, no connection). One try was not enough: on 21 Dec 2026 a single 502
    made the check skip its comparison, and a week later the answer came at the fifth try. A wrong
    address or an odd body is not temporary, so that returns None at once. None never triggers a
    redeploy: that would be a guess.
    """
    for attempt in range(READY_TRIES):
        step = min(attempt, LONGEST_STEP)
        wait = FIRST_WAIT_SECONDS * 2**step
        try:
            response = get(f"{url}/ready", timeout=READY_TIMEOUT_SECONDS)
            if response.status_code not in RETRY_STATUSES:
                response.raise_for_status()
                provenance = response.json()["provenance"]
                hashes = {name: provenance[name] for name in DENGUE_HASHES}
                return hashes if all(hashes.values()) else None
            problem = f"HTTP {response.status_code}"
            wait = wait_seconds(response, step)
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = type(error).__name__
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            logger.warning("Could not read the live service's data hashes: %s", error)
            return None

        logger.warning("Live service: %s (try %d of %d)", problem, attempt + 1, READY_TRIES)
        if attempt < READY_TRIES - 1:
            sleep(wait)
    return None


def needs_redeploy(new: dict[str, str], live: dict[str, str] | None) -> bool:
    """True when the live service was trained on another version of a dengue file.

    /ready shows only the first characters of each hash, so compare by prefix.
    """
    return live is not None and any(not new[name].startswith(live[name]) for name in DENGUE_HASHES)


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
    skipped = skipped_weeks(df)
    weeks = [pd.Timestamp(week) for week in sorted(pd.to_datetime(df["start_date"]).unique())]
    trusted = [week for week in weeks if week not in skipped]
    used = set(trusted[-(MAX_LAG + 1) :])
    return sorted(week for week in set(flagged) if week in used)


def build_summary(
    df: pd.DataFrame,
    problems: list[str],
    age: int,
    old_hash: str | None,
    new_hash: str,
    flagged: list[pd.Timestamp] | None = None,
    live_hashes: dict[str, str] | None = None,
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
        f"- weeks from NDCU reports: {count_report_weeks(df)}",
        f"- age: {age} week(s)",
        f"- hash changed: {hash_changed}",
        f"- incomplete-looking weeks: {format_weeks(flagged or [])}",
        f"- mixed-up weeks (cases in the wrong areas): {format_weeks(mixed_up or [])}",
        f"- copied weeks (same as the week before): {format_weeks(copied or [])}",
        f"- live service data: {', '.join(live_hashes.values()) if live_hashes else 'unknown'}",
        f"- redeploy requested: {'yes' if redeploy else 'no'}",
        f"- problems: {len(problems)}",
    ]
    if problems:
        lines.append("")
        lines.extend(f"- {p}" for p in problems)
    return "\n".join(lines) + "\n"


def count_report_weeks(df: pd.DataFrame) -> int:
    if "source" not in df.columns:
        return 0
    return df.loc[df["source"] == NDCU, "start_date"].nunique()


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


def use_published(path: Path, url: str) -> None:
    """Download the published table when the workflow didn't collect a newer one."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(download(url))


def main() -> int:
    use_published(NDCU_CSV, TABLE_URL)
    use_published(WEATHER_CSV, CONFIG["weather"]["table"])
    weather_end = pd.read_csv(WEATHER_CSV, usecols=["date"], parse_dates=["date"])["date"].max()

    with tempfile.TemporaryDirectory() as tmp:
        rda_path = Path(tmp) / "srilanka_weekly_data.rda"
        csv_path = Path(tmp) / "dengue_weekly.csv"
        download_rda(RAW_URL, rda_path)
        df = combine(rda_to_csv(rda_path, csv_path), read_table(NDCU_CSV.read_bytes()))

        problems = validate(df)
        flagged = incomplete_weeks(df)
        at_risk = weeks_outside_skip(df, flagged)
        if at_risk:
            problems.append(
                f"week(s) {format_weeks(at_risk)} look incomplete but are not skipped, "
                "so today's forecasts use them"
            )
        mixed_up = mixed_up_weeks(df)
        copied = copied_weeks(df)
        used_today = weeks_used_today(df, mixed_up + copied)
        if used_today:
            problems.append(
                f"week(s) {format_weeks(used_today)} are mixed up or copied, "
                "and today's forecasts use them"
            )
        gap = weather_gap(df, weather_end)
        if gap:
            problems.append(gap)
        age = data_age_weeks(df, date.today())

        new_hash = sha256(rda_path)
        provenance_path = CONFIG["paths"]["reports"] / "provenance.json"
        old_hash = None
        if provenance_path.exists():
            record = json.loads(provenance_path.read_text(encoding="utf-8"))
            old_hash = record.get("data", {}).get("dengue_rda_sha256")

        live = live_data_hashes()
        if live is None:
            write_github_output("live_unknown", "true")
        new = {"dengue_rda_sha256": new_hash, "ndcu_csv_sha256": sha256(NDCU_CSV)}
        redeploy = not problems and needs_redeploy(new, live)
        if redeploy:
            write_github_output("redeploy", "true")

        summary = build_summary(
            df,
            problems,
            age,
            old_hash,
            new_hash,
            flagged,
            live,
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
