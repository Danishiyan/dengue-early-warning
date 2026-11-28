"""Download daily weather for each health area from the Open-Meteo archive.

Source: Open-Meteo historical weather API (data licence CC BY 4.0)
https://open-meteo.com/en/docs/historical-weather-api
"""

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from src.config import load_config
from src.log import setup_logging

logger = logging.getLogger(__name__)

CONFIG = load_config()
WEATHER = CONFIG["weather"]
WEATHER_CSV = CONFIG["paths"]["weather_daily"]
RAW_CSV = CONFIG["paths"]["raw_csv"]

# Rough box around Sri Lanka. A point outside it is a wrong coordinate
# (the geocoder once placed Matara in Indonesia).
SRI_LANKA_LAT = (5.8, 9.9)
SRI_LANKA_LON = (79.5, 82.0)


def check_locations(locations: dict) -> None:
    """Stop if any area's point lies outside Sri Lanka."""
    outside = {
        area: (lat, lon)
        for area, (lat, lon) in locations.items()
        if not (SRI_LANKA_LAT[0] <= lat <= SRI_LANKA_LAT[1])
        or not (SRI_LANKA_LON[0] <= lon <= SRI_LANKA_LON[1])
    }
    if outside:
        raise ValueError(f"Locations outside Sri Lanka: {outside}")


def check_area_names(locations: dict, raw_csv: Path = RAW_CSV) -> None:
    """Stop if the config's area names differ from the dengue data's names."""
    dengue_areas = set(pd.read_csv(raw_csv, usecols=["district"])["district"])
    missing = dengue_areas - set(locations)
    extra = set(locations) - dengue_areas
    if missing or extra:
        raise ValueError(f"Area names differ. No weather for: {missing}. Unknown: {extra}")


def fetch_weather(locations: dict, end_date: date) -> pd.DataFrame:
    """Fetch all areas in one request; return one row per area per day."""
    areas = list(locations)
    params = {
        "latitude": ",".join(str(locations[a][0]) for a in areas),
        "longitude": ",".join(str(locations[a][1]) for a in areas),
        "start_date": WEATHER["start_date"],
        "end_date": end_date.isoformat(),
        "daily": ",".join(WEATHER["variables"]),
        "timezone": "Asia/Colombo",
    }
    logger.info(
        "Requesting daily weather for %d areas, %s to %s",
        len(areas),
        params["start_date"],
        params["end_date"],
    )
    response = requests.get(WEATHER["url"], params=params, timeout=120)
    response.raise_for_status()
    results = response.json()
    if isinstance(results, dict):  # one location comes back as an object, not a list
        results = [results]

    frames = []
    for area, result in zip(areas, results, strict=True):
        daily = pd.DataFrame(result["daily"]).rename(columns={"time": "date"})
        daily.insert(0, "district", area)
        frames.append(daily)
    return pd.concat(frames, ignore_index=True)


def save(df: pd.DataFrame, path: Path = WEATHER_CSV) -> None:
    """Write the CSV and report any missing values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %s: %d rows, %d areas", path.name, len(df), df["district"].nunique())
    missing = df[WEATHER["variables"]].isna().sum()
    if missing.any():
        logger.warning("Missing values per column:\n%s", missing.to_string())


if __name__ == "__main__":
    setup_logging()
    locations = WEATHER["locations"]
    check_locations(locations)
    check_area_names(locations)
    # The newest days can still be filling in, so stop two days before today.
    save(fetch_weather(locations, end_date=date.today() - timedelta(days=2)))
