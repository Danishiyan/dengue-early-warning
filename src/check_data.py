"""Weekly check that the upstream dengue data is still well-formed and not too old.

Downloads the .rda to a temp folder (never touches data/raw), runs it through the same
rda_to_csv conversion used by the pipeline, and reports problems without changing any
tracked file. Meant to run on a schedule (.github/workflows/data-check.yml).
"""

import json
import logging
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.download_data import RAW_URL, download_rda, rda_to_csv
from src.log import setup_logging
from src.provenance import sha256

logger = logging.getLogger(__name__)

CONFIG = load_config()
REQUIRED_COLUMNS = ["year", "week", "start_date", "end_date", "district", "cases"]
EXPECTED_AREAS = 26
MAX_GAP_DAYS = 9
GAP_START_YEAR = 2010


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


def data_age_weeks(df: pd.DataFrame, today: date) -> int:
    """Whole weeks between the newest reporting week and today."""
    newest = pd.to_datetime(df["start_date"]).max()
    return (pd.Timestamp(today) - newest).days // 7


def build_summary(
    df: pd.DataFrame, problems: list[str], age: int, old_hash: str | None, new_hash: str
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
        f"- problems: {len(problems)}",
    ]
    if problems:
        lines.append("")
        lines.extend(f"- {p}" for p in problems)
    return "\n".join(lines) + "\n"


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
        age = data_age_weeks(df, date.today())

        new_hash = sha256(rda_path)
        provenance_path = CONFIG["paths"]["reports"] / "provenance.json"
        old_hash = None
        if provenance_path.exists():
            record = json.loads(provenance_path.read_text(encoding="utf-8"))
            old_hash = record.get("data", {}).get("dengue_rda_sha256")

        summary = build_summary(df, problems, age, old_hash, new_hash)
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
