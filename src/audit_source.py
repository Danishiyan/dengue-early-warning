"""Command line: download every past release of the dengue data and audit it.

    python -m src.audit_source --output-dir reports/source-audit-<date>

Research only (see docs/DATA_AUDIT.md). Reads denguedatahub's public git history through
GitHub's REST API (one call, no token needed) and raw file downloads. Writes two CSVs to a
NEW directory so earlier audit results are never overwritten.
"""

import argparse
import logging
import tempfile
from pathlib import Path

import pandas as pd
import pyreadr
import requests

from src.log import setup_logging
from src.source_audit import normalise_release, publication_lag, release_list, tail_revisions

logger = logging.getLogger(__name__)

REPO = "thiyangt/denguedatahub"
DATA_FILE = "data/srilanka_weekly_data.rda"
COMMITS_URL = f"https://api.github.com/repos/{REPO}/commits"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{{sha}}/{DATA_FILE}"


def download_releases() -> dict[pd.Timestamp, pd.DataFrame]:
    """Every readable release of the data file, keyed by commit time."""
    response = requests.get(COMMITS_URL, params={"path": DATA_FILE, "per_page": 100}, timeout=60)
    response.raise_for_status()
    releases = {}
    for published, sha in release_list(response.json()):
        raw = requests.get(RAW_URL.format(sha=sha), timeout=60)
        raw.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".rda") as handle:
            handle.write(raw.content)
            handle.flush()
            try:
                table = next(iter(pyreadr.read_r(handle.name).values()))
                releases[published] = normalise_release(table)
            except Exception as err:  # one historical commit holds a broken file
                logger.warning("Skipped release %s (%s): %s", published, sha[:7], err)
    logger.info("Read %d releases of %s", len(releases), DATA_FILE)
    return releases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for CSVs")
    parser.add_argument("--since", default="2024-01-01", help="Only releases on/after this date")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    releases = download_releases()
    since = pd.Timestamp(args.since)
    recent = {date: data for date, data in releases.items() if date >= since}

    lag = publication_lag(releases)
    revisions = tail_revisions(recent)
    lag.to_csv(args.output_dir / "publication_lag.csv", index=False)
    revisions.to_csv(args.output_dir / "tail_revisions.csv", index=False)

    recent_lag = lag[lag["published"] >= since]["lag_days"]
    logger.info(
        "Releases since %s: lag %d-%d days (median %d); recent area-weeks changed later: %d of %d",
        since.date(),
        recent_lag.min(),
        recent_lag.max(),
        recent_lag.median(),
        revisions["area_weeks_changed"].sum(),
        revisions["area_weeks_compared"].sum(),
    )


if __name__ == "__main__":
    setup_logging()
    main()
