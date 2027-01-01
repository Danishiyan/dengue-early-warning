"""Clean the weekly dengue data and build model features."""

import logging

import numpy as np
import pandas as pd

from src.config import load_config
from src.log import setup_logging

logger = logging.getLogger(__name__)

CONFIG = load_config()
RAW_CSV = CONFIG["paths"]["raw_csv"]
FEATURES_CSV = CONFIG["paths"]["features_csv"]

START_YEAR = CONFIG["data"]["start_year"]
RECENT_WEEKS = CONFIG["data"]["recent_weeks"]
LAGS = range(1, CONFIG["data"]["max_lag"] + 1)
HORIZONS = CONFIG["data"]["horizons"]
WEATHER_CSV = CONFIG["paths"]["weather_daily"]
WINDOW = CONFIG["weather"]["window_weeks"]
WEATHER_FEATURES = ["rain_recent", "rain_before", "temp_recent", "humidity_recent"]
# v1.4 variant A (docs/EXPERIMENT_PLAN.md): 4-week blocks, (start, end) in weeks before week t.
WEATHER_BLOCKS = {1: (0, 3), 2: (4, 7), 3: (8, 11)}  # block 1 = t-3..t, 2 = t-7..t-4, 3 = t-11..t-8
WEATHER_BLOCK_FEATURES = (
    [f"rain_b{b}" for b in WEATHER_BLOCKS]
    + [f"temp_b{b}" for b in WEATHER_BLOCKS]
    + [f"humidity_b{b}" for b in WEATHER_BLOCKS]
)


def add_missing_weeks(df: pd.DataFrame) -> pd.DataFrame:
    """Give every area a row for every reporting week.

    lag and target columns use shift(), which counts rows, not weeks. If an area has no
    row for a week, its lags would silently use the wrong weeks. A missing week gets
    cases = NaN, so the rows that depend on it are dropped later instead of being wrong.
    """
    weeks = df[["year", "week", "start_date", "end_date"]].drop_duplicates("start_date")
    areas = df[["district"]].drop_duplicates()
    full = areas.merge(weeks, how="cross")
    out = full.merge(
        df[["district", "start_date", "cases"]], on=["district", "start_date"], how="left"
    )

    missing = out[out["cases"].isna()]
    for _, row in missing.iterrows():
        logger.warning(
            "Missing week: %s, %s (week %d of %d)",
            row["district"],
            row["start_date"].date(),
            row["week"],
            row["year"],
        )
    return out


def skipped_weeks(df: pd.DataFrame) -> list[pd.Timestamp]:
    """The newest weeks that are still being reported, so forecasts don't start from them.

    That is the newest RECENT_WEEKS weeks, except weeks from the NDCU reports: their first count is
    already 99 to 100% of the later one.
    """
    newest = sorted(pd.to_datetime(df["start_date"]).unique())[-RECENT_WEEKS:]
    complete = (
        set(df.loc[df["source"] == "ndcu", "start_date"]) if "source" in df.columns else set()
    )
    return [pd.Timestamp(week) for week in newest if week not in complete]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning decisions from the EDA notebook."""
    skipped = skipped_weeks(df)
    df = add_missing_weeks(df[df["year"] >= START_YEAR])
    df["week_of_year"] = df["week"].clip(upper=52)

    df["is_recent"] = df["start_date"].isin(skipped)

    return df.sort_values(["district", "start_date"]).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag, rolling, seasonal and target columns for each area."""
    df = df.copy()
    by_area = df.groupby("district")["cases"]

    for k in LAGS:
        df[f"lag_{k}"] = by_area.shift(k)
    df["rolling_mean_4"] = df[["lag_1", "lag_2", "lag_3", "lag_4"]].mean(axis=1)

    angle = 2 * np.pi * df["week_of_year"] / 52
    df["week_sin"] = np.sin(angle)
    df["week_cos"] = np.cos(angle)

    df["target"] = by_area.shift(-1)
    # One target per horizon: cases h weeks later in the same area (1 row = 1 week,
    # guaranteed by add_missing_weeks). A target is only trusted if its week is fully
    # reported; past the end of the data the week is unknown, so it counts as not reported.
    reported = ~df["is_recent"]
    for h in HORIZONS:
        df[f"target_h{h}"] = by_area.shift(-h)
        df[f"target_h{h}_reported"] = reported.groupby(df["district"]).shift(-h).eq(True)
        # Real start date of the label week; reporting weeks are not always 7 days
        # (e.g. 2025-12-20 -> 2025-12-29).
        df[f"target_h{h}_week"] = df.groupby("district")["start_date"].shift(-h)
        df[f"seasonal_naive_h{h}"] = by_area.shift(52 - h)  # cases 52 weeks before the target week
    df["rolling_level_4"] = df[["cases", "lag_1", "lag_2", "lag_3"]].mean(axis=1)
    # Drop rows whose own week or any lag week is missing (see add_missing_weeks).
    return df.dropna(subset=["cases", *[f"lag_{k}" for k in LAGS]]).reset_index(drop=True)


def weekly_weather(daily: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Put each day's weather into the dengue reporting week that contains it.

    Uses every reporting week in the raw data (including 2009), so the first
    weeks of 2010 still have earlier weeks for their weather features.
    Rain is summed over the week; temperature and humidity are averaged.
    Each variable is set to NaN unless IT has 7 non-null daily values that week -- counted
    per variable, not by the number of daily rows present, so one variable's missing or null
    day never silently leaves the other two variables looking complete.
    Repeated area/date readings are ambiguous: invalidate every copy of that day's
    measurements and warn, so duplicates cannot inflate rain or hide a missing day.
    """
    duplicate_days = daily.duplicated(["district", "date"], keep=False)
    if duplicate_days.any():
        daily = daily.copy()
        variables = ["precipitation_sum", "temperature_2m_mean", "relative_humidity_2m_mean"]
        daily.loc[duplicate_days, variables] = np.nan
        logger.warning(
            "Invalidated %d duplicate weather rows (repeated district/date)",
            int(duplicate_days.sum()),
        )
    weeks = raw[["start_date", "end_date"]].drop_duplicates("start_date").sort_values("start_date")
    tagged = pd.merge_asof(daily.sort_values("date"), weeks, left_on="date", right_on="start_date")
    tagged = tagged[tagged["date"] <= tagged["end_date"]]
    weekly = (
        tagged.groupby(["district", "start_date"])
        .agg(
            rain=("precipitation_sum", "sum"),
            temp=("temperature_2m_mean", "mean"),
            humidity=("relative_humidity_2m_mean", "mean"),
            rain_days=("precipitation_sum", "count"),
            temp_days=("temperature_2m_mean", "count"),
            humidity_days=("relative_humidity_2m_mean", "count"),
        )
        .reset_index()
    )
    weekly.loc[weekly["rain_days"] < 7, "rain"] = np.nan
    weekly.loc[weekly["temp_days"] < 7, "temp"] = np.nan
    weekly.loc[weekly["humidity_days"] < 7, "humidity"] = np.nan
    return weekly.drop(columns=["rain_days", "temp_days", "humidity_days"])


def add_weather_features(weekly: pd.DataFrame) -> pd.DataFrame:
    """Rolling weather summaries per area, using only week t and earlier weeks."""
    weekly = weekly.sort_values(["district", "start_date"]).reset_index(drop=True)
    by_area = weekly.groupby("district")

    weekly["rain_recent"] = by_area["rain"].transform(lambda s: s.rolling(WINDOW).sum())
    weekly["temp_recent"] = by_area["temp"].transform(lambda s: s.rolling(WINDOW).mean())
    weekly["humidity_recent"] = by_area["humidity"].transform(lambda s: s.rolling(WINDOW).mean())
    weekly["rain_before"] = weekly.groupby("district")["rain_recent"].shift(WINDOW)
    return weekly[["district", "start_date", *WEATHER_FEATURES]]


def fill_missing_weeks(weekly: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Add a NaN row for every raw reporting week missing from a district's weekly weather.

    add_weather_blocks shifts by row position, not by date, so a week silently missing from
    `weekly` would shift every later block in that district onto the wrong weeks. Filling the
    gap with NaN gets the same treatment as a partial week: min_periods=4 only NaNs the blocks
    that actually cover the missing week. A gap in the weather source must never break the
    Docker/Render build, so this logs a warning and fills instead of raising.
    """
    all_weeks = sorted(raw["start_date"].drop_duplicates())
    filled_rows = []
    for district, group in weekly.groupby("district"):
        present = set(group["start_date"])
        first, last = min(present), max(present)
        missing = sorted(w for w in all_weeks if first <= w <= last and w not in present)
        if not missing:
            continue
        dates = ", ".join(w.date().isoformat() for w in missing)
        logger.warning("%s: filled %d missing weather week(s): %s", district, len(missing), dates)
        filled_rows.extend(
            {
                "district": district,
                "start_date": w,
                "rain": np.nan,
                "temp": np.nan,
                "humidity": np.nan,
            }
            for w in missing
        )

    if not filled_rows:
        return weekly.sort_values(["district", "start_date"]).reset_index(drop=True)
    filled = pd.DataFrame(filled_rows)
    return (
        pd.concat([weekly, filled], ignore_index=True)
        .sort_values(["district", "start_date"])
        .reset_index(drop=True)
    )


def add_weather_blocks(weekly: pd.DataFrame) -> pd.DataFrame:
    """Rain sum and mean temperature/humidity over three 4-week blocks per area (v1.4 variant A).

    Block 1 = weeks t-3..t, block 2 = t-7..t-4, block 3 = t-11..t-8. Shifting by the block's start
    before rolling means a block for week t only ever uses week t or earlier weeks. min_periods=4
    means any missing week inside a block makes that block NaN, instead of silently using 3 weeks.
    """
    weekly = weekly.sort_values(["district", "start_date"]).reset_index(drop=True)
    by_area = weekly.groupby("district")

    for b, (start, _end) in WEATHER_BLOCKS.items():
        weekly[f"rain_b{b}"] = by_area["rain"].transform(
            lambda s, start=start: s.shift(start).rolling(4, min_periods=4).sum()
        )
        weekly[f"temp_b{b}"] = by_area["temp"].transform(
            lambda s, start=start: s.shift(start).rolling(4, min_periods=4).mean()
        )
        weekly[f"humidity_b{b}"] = by_area["humidity"].transform(
            lambda s, start=start: s.shift(start).rolling(4, min_periods=4).mean()
        )
    return weekly[["district", "start_date", *WEATHER_BLOCK_FEATURES]]


if __name__ == "__main__":
    setup_logging()
    raw = pd.read_csv(RAW_CSV, parse_dates=["start_date", "end_date"])
    data = add_features(clean(raw))

    daily = pd.read_csv(WEATHER_CSV, parse_dates=["date"])
    weekly = weekly_weather(daily, raw)
    weather = add_weather_features(weekly)
    weekly = fill_missing_weeks(weekly, raw)
    weather_blocks = add_weather_blocks(weekly)
    data = data.merge(weather, on=["district", "start_date"], how="left")
    data = data.merge(weather_blocks, on=["district", "start_date"], how="left")
    missing = data[WEATHER_FEATURES].isna().sum()
    if missing.any():
        logger.warning("Rows without weather features:\n%s", missing.to_string())
    missing_blocks = data[WEATHER_BLOCK_FEATURES].isna().sum()
    if missing_blocks.any():
        logger.warning("Rows without weather block features:\n%s", missing_blocks.to_string())

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(FEATURES_CSV, index=False)
    logger.info("Saved %s: %d rows, %d columns", FEATURES_CSV.name, len(data), data.shape[1])

    cols = ["start_date", "cases", "lag_1", "lag_2", "rolling_mean_4", "target"]
    logger.info(
        "Colombo, last 3 weeks:\n%s",
        data.loc[data["district"] == "Colombo", cols].tail(3).to_string(index=False),
    )
