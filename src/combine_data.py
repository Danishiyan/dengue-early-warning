"""Join the two dengue sources: denguedatahub for the history, the NDCU reports for new weeks.

denguedatahub goes back to 2006, but it is updated by hand and its newest weeks are incomplete.
The NDCU table (src/ndcu_update.py) is current and complete, but starts in June 2026. When both
have a week, the NDCU number is used.

    python -m src.combine_data     # after src.download_data

It rewrites data/raw/dengue_weekly.csv with a `source` column. src/features.py uses that column:
only denguedatahub's newest weeks are skipped as "still being reported".
"""

import logging
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.log import setup_logging
from src.ndcu_update import TABLE_URL, WEEK, download, read_table

logger = logging.getLogger(__name__)

CONFIG = load_config()
RAW_CSV = CONFIG["paths"]["raw_csv"]
NDCU_CSV = CONFIG["paths"]["ndcu_weekly"]
HISTORY, NDCU = "denguedatahub", "ndcu"


def as_history_rows(ndcu: pd.DataFrame) -> pd.DataFrame:
    """The NDCU table with the same columns as denguedatahub.

    Both use weeks from Monday to Sunday since January 2026, and denguedatahub numbers them like
    the ISO calendar (the week of 7 September 2026 is week 37 in both).
    """
    iso = ndcu["start_date"].dt.isocalendar()
    return pd.DataFrame(
        {
            "year": iso["year"].astype(int),
            "week": iso["week"].astype(int),
            "start_date": ndcu["start_date"],
            "end_date": ndcu["start_date"] + pd.Timedelta(days=6),
            "district": ndcu["district"],
            "cases": ndcu["cases"],
            "source": NDCU,
        }
    )


def combine(history: pd.DataFrame, ndcu: pd.DataFrame) -> pd.DataFrame:
    """All weeks of both sources, one row per area and week. The NDCU number wins."""
    if set(ndcu["district"]) != set(history["district"]):
        raise ValueError(
            "the sources have different areas: "
            f"{sorted(set(ndcu['district']) ^ set(history['district']))}"
        )
    first, last = ndcu["start_date"].min(), history["start_date"].max()
    if first > last + WEEK:
        raise ValueError(f"no data between {last.date()} and {first.date()}")

    covered = history["start_date"].isin(ndcu["start_date"])
    kept = history[~covered].assign(source=HISTORY)
    both = pd.concat([kept, as_history_rows(ndcu)], ignore_index=True)
    return both.sort_values(["district", "start_date"]).reset_index(drop=True)


def combine_files(raw_csv: Path = RAW_CSV, ndcu_csv: Path = NDCU_CSV) -> pd.DataFrame:
    """Add the NDCU weeks to the raw CSV. Running it twice gives the same file."""
    history = pd.read_csv(raw_csv, parse_dates=["start_date", "end_date"])
    if "source" in history.columns:  # already combined: start again from the history part
        history = history[history["source"] == HISTORY].drop(columns="source")
    combined = combine(history, read_table(ndcu_csv.read_bytes()))
    combined.to_csv(raw_csv, index=False)

    weeks = combined.drop_duplicates("start_date")["source"].value_counts()
    logger.info(
        "Saved %s: %d weeks from denguedatahub, %d from the NDCU reports, newest week %s",
        raw_csv.name,
        weeks[HISTORY],
        weeks[NDCU],
        combined["start_date"].max().date(),
    )
    return combined


if __name__ == "__main__":
    setup_logging()
    if not NDCU_CSV.exists():  # the Docker build and src.ndcu_update put the table there first
        NDCU_CSV.parent.mkdir(parents=True, exist_ok=True)
        NDCU_CSV.write_bytes(download(TABLE_URL))
    combine_files()
