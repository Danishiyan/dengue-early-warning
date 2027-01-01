"""Add the newest days to the weather table.

Each run asks Open-Meteo only for the days after the last saved one, plus the newest two weeks
again, because the archive can still correct them. A missed run is filled by the next one. It is
one small request per week, so the free limit that broke a deploy on 4 December 2026 is far away.

    python -m src.weather_update               # the published table + the newest days
    python -m src.weather_update --published   # only download the published table
    python -m src.weather_update --new         # start from the pinned snapshot (first run only)

The result is saved to data/external/weather_daily.csv. Publishing it is a separate step.
"""

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.download_weather import WEATHER, WEATHER_CSV, check_locations, fetch_weather
from src.log import setup_logging
from src.ndcu_update import download
from src.weather_snapshot import SNAPSHOT, fetch_snapshot

logger = logging.getLogger(__name__)

VARIABLES = WEATHER["variables"]
DAY = pd.Timedelta(days=1)


def drop_unfinished_days(new: pd.DataFrame) -> pd.DataFrame:
    """Leave out the days at the end that the archive hasn't filled for every area yet."""
    complete = new[VARIABLES].notna().all(axis=1).groupby(new["date"]).all()
    return new[new["date"] <= complete[complete].index.max()]


def extend(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """The old table with the new days added. For a day in both, the new value is used."""
    before = old[old["date"] < new["date"].min()]
    table = pd.concat([before, new], ignore_index=True)
    return table.sort_values(["district", "date"]).reset_index(drop=True)


def check_table(table: pd.DataFrame, areas: set[str]) -> None:
    """Stop unless every area has exactly one complete row for every day."""
    if set(table["district"]) != areas:
        raise ValueError(f"areas differ: {sorted(set(table['district']) ^ areas)}")
    if table[VARIABLES].isna().any().any():
        raise ValueError("the weather table has missing values")
    days = pd.date_range(table["date"].min(), table["date"].max(), freq=DAY)
    for area, dates in table.groupby("district")["date"]:
        if len(dates) != len(days) or set(dates) != set(days):
            raise ValueError(f"{area} doesn't have exactly one row for every day")


def update(path: Path = WEATHER_CSV, today: date | None = None, fetch=fetch_weather) -> None:
    """Extend the table at `path` up to two days ago. Nothing is saved if a check fails."""
    old = pd.read_csv(path, parse_dates=["date"])
    last = old["date"].max()
    start = last - (WEATHER["refresh_days"] - 1) * DAY
    end = (today or date.today()) - timedelta(days=2)  # the archive is about two days behind

    new = fetch(WEATHER["locations"], end, start_date=start.date().isoformat())
    new = drop_unfinished_days(new.assign(date=pd.to_datetime(new["date"])))
    if new["date"].max() < last:
        raise ValueError(f"the archive now ends before {last.date()}, the last saved day")
    table = extend(old, new)
    check_table(table, set(WEATHER["locations"]))
    table.to_csv(path, index=False)

    both = old.merge(new, on=["district", "date"], suffixes=("_old", "_new"))
    corrected = sum((both[f"{v}_old"] != both[f"{v}_new"]) for v in VARIABLES).gt(0).sum()
    logger.info(
        "Saved %s: %d new days, now %s to %s; %d of %d repeated rows were corrected",
        path.name,
        (table["date"].max() - last).days,
        table["date"].min().date(),
        table["date"].max().date(),
        corrected,
        len(both),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add the newest days to the weather table.")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--new", action="store_true", help="start from the pinned snapshot")
    start.add_argument("--published", action="store_true", help="download the table, add nothing")
    args = parser.parse_args()
    setup_logging()
    check_locations(WEATHER["locations"])
    if args.new:
        fetch_snapshot(SNAPSHOT["url"], SNAPSHOT["sha256"])
    else:
        # If this fails, the run stops: starting again from less data could lose days.
        WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)
        WEATHER_CSV.write_bytes(download(WEATHER["table"]))
    if not args.published:
        update()
