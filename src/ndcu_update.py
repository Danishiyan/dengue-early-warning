"""Collect the weekly NDCU reports into one table of cases per area and week.

Each run reads every report in the ReliefWeb feed (the newest 20), so a week that was missed
before is added later without extra work. Every report also repeats the week before. When a week
is in several reports, the newest report wins, because it holds the corrected number.

    python -m src.ndcu_update                 # the published table + the feed
    python -m src.ndcu_update a.pdf b.pdf     # also these files, for reports the feed doesn't have
    python -m src.ndcu_update --new a.pdf     # start an empty table instead (first run only)

The result is saved to data/external/ndcu_weekly.csv. Publishing it is a separate step.
"""

import argparse
import logging
import xml.etree.ElementTree as ET
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd
import requests

from src.config import load_config
from src.log import setup_logging
from src.ndcu import ReportError, read_report

logger = logging.getLogger(__name__)

CONFIG = load_config()
FEED_URL = CONFIG["ndcu"]["feed"]
TABLE_URL = CONFIG["ndcu"]["table"]
TABLE_CSV = CONFIG["paths"]["ndcu_weekly"]

COLUMNS = ["start_date", "district", "cases", "report_week"]
WEEK = pd.Timedelta(weeks=1)


def download(url: str, get=requests.get) -> bytes:
    response = get(url, timeout=60)
    response.raise_for_status()
    return response.content


def report_links(feed: bytes) -> list[str]:
    """PDF links of the weekly reports in the feed. Other search results are left out."""
    links = [tag.get("url", "") for tag in ET.fromstring(feed).iter("enclosure")]
    links = [url for url in links if "weekly-dengue-update" in url.lower()]
    if not links:
        # An empty list would look like "no new reports" and hide that the feed has changed.
        raise ValueError(
            "the feed has no Weekly Dengue Update PDFs, so its format may have changed"
        )
    return links


def read_table(csv: bytes) -> pd.DataFrame:
    """The table published by an earlier run."""
    return pd.read_csv(StringIO(csv.decode("utf-8")), parse_dates=["start_date", "report_week"])[
        COLUMNS
    ]


def read_all(reports: dict[str, BytesIO | Path]) -> tuple[list[pd.DataFrame], dict[str, str]]:
    """Read the reports. One that can't be read safely is refused and doesn't stop the others."""
    tables, refused = [], {}
    for name, pdf in reports.items():
        try:
            table = read_report(pdf)
        except ReportError as error:
            refused[name] = str(error)
            continue
        tables.append(table.assign(report_week=table["start_date"].max()))
    return tables, refused


def merge(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """One row per area and week, taken from the newest report that has the week."""
    merged = pd.concat(tables, ignore_index=True)
    merged = merged.sort_values("report_week", kind="stable")
    merged = merged.drop_duplicates(["start_date", "district"], keep="last")
    return merged.sort_values(["start_date", "district"])[COLUMNS].reset_index(drop=True)


def missing_weeks(table: pd.DataFrame) -> list[pd.Timestamp]:
    """Weeks between the first and the newest one that no report covers."""
    weeks = table["start_date"]
    return [
        week
        for week in pd.date_range(weeks.min(), weeks.max(), freq=WEEK)
        if week not in set(weeks)
    ]


def update(files: list[Path], new: bool, get=requests.get, path: Path = TABLE_CSV) -> list[str]:
    """Build the table and save it. Returns the problems a person should look at."""
    # If the published table can't be downloaded, this stops with an error. Carrying on without it
    # would publish a shorter table and lose the weeks that are no longer in the feed.
    tables = [] if new else [read_table(download(TABLE_URL, get))]
    reports = {file.name: file for file in files}
    links = report_links(download(FEED_URL, get))  # newest first
    for url in links:
        reports[url] = BytesIO(download(url, get))

    read, refused = read_all(reports)
    # An older report stays in the feed for months, and the report after it repeats its week. So a
    # refused one is only a problem when it is the newest or was given by hand. If its week is
    # really missing, missing_weeks() below finds it.
    problems = []
    for name, reason in refused.items():
        if name in links[1:]:
            logger.warning("Refused an older report: %s: %s", name, reason)
        else:
            problems.append(f"{name}: {reason}")
    table = merge(tables + read)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)

    logger.info("Read %d of %d reports", len(read), len(reports))
    logger.info(
        "Saved %s: %d rows, %d weeks, %s to %s",
        path.name,
        len(table),
        table["start_date"].nunique(),
        table["start_date"].min().date(),
        table["start_date"].max().date(),
    )
    return problems + [f"no report covers the week of {w.date()}" for w in missing_weeks(table)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect the weekly NDCU reports in one table.")
    parser.add_argument("files", nargs="*", type=Path, help="extra report PDFs")
    parser.add_argument("--new", action="store_true", help="start with an empty table")
    args = parser.parse_args()
    setup_logging()
    found = update(args.files, args.new)
    for problem in found:
        logger.error(problem)
    raise SystemExit(1 if found else 0)
