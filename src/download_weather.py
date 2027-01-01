"""Download daily weather for each health area from the Open-Meteo archive.

Source: Open-Meteo historical weather API (data licence CC BY 4.0)
https://open-meteo.com/en/docs/historical-weather-api
"""

import logging
import time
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

# Open-Meteo answers 429 when its free rate limit is hit (several builds in a row did this
# on 4 Dec 2026 and the Render deploy failed). Wait and try again instead of failing at once.
RETRY_STATUSES = {429, 500, 502, 503, 504}
ATTEMPTS = 4
FIRST_WAIT_SECONDS = 30
MAX_WAIT_SECONDS = 300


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


def wait_seconds(response: requests.Response, attempt: int) -> float:
    """How long to wait before the next try: the server's Retry-After if it gives one,
    otherwise 30 s, 60 s, 120 s ... (exponential backoff), never more than MAX_WAIT_SECONDS."""
    retry_after = response.headers.get("Retry-After", "")
    if retry_after.isdigit():
        return min(float(retry_after), MAX_WAIT_SECONDS)
    return min(FIRST_WAIT_SECONDS * 2**attempt, MAX_WAIT_SECONDS)


def get_with_retry(url: str, params: dict, sleep=time.sleep) -> requests.Response:
    """GET that retries rate-limit (429) and server (5xx) errors, then raises if still failing."""
    for attempt in range(ATTEMPTS):
        response = requests.get(url, params=params, timeout=120)
        if response.status_code not in RETRY_STATUSES or attempt == ATTEMPTS - 1:
            break
        wait = wait_seconds(response, attempt)
        logger.warning(
            "Weather API returned %d (try %d of %d); waiting %.0f s",
            response.status_code,
            attempt + 1,
            ATTEMPTS,
            wait,
        )
        sleep(wait)
    response.raise_for_status()
    return response


def fetch_weather(
    locations: dict, end_date: date, start_date: str = WEATHER["start_date"]
) -> pd.DataFrame:
    """Fetch all areas in one request; return one row per area per day."""
    areas = list(locations)
    params = {
        "latitude": ",".join(str(locations[a][0]) for a in areas),
        "longitude": ",".join(str(locations[a][1]) for a in areas),
        "start_date": start_date,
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
    results = get_with_retry(WEATHER["url"], params).json()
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
