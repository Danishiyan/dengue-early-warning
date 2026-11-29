"""Tests for the v1.4 variant A weather block features (docs/EXPERIMENT_PLAN.md)."""

import logging

import numpy as np
import pandas as pd

from src.features import (
    WEATHER_BLOCK_FEATURES,
    add_weather_blocks,
    fill_missing_weeks,
    weekly_weather,
)


def make_raw(n_weeks: int) -> pd.DataFrame:
    starts = pd.date_range("2024-01-01", periods=n_weeks, freq="7D")
    return pd.DataFrame({"start_date": starts, "end_date": starts + pd.Timedelta(days=6)})


def make_daily(n_days: int, district: str = "Colombo") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "district": district,
            "date": dates,
            "precipitation_sum": 1.0,
            "temperature_2m_mean": 27.0,
            "relative_humidity_2m_mean": 80.0,
        }
    )


def make_weekly(n_weeks: int) -> pd.DataFrame:
    """Weekly weather with a distinct, hand-checkable value per week."""
    starts = pd.date_range("2024-01-01", periods=n_weeks, freq="7D")
    return pd.DataFrame(
        {
            "district": "Colombo",
            "start_date": starts,
            "rain": [float(i) for i in range(n_weeks)],
            "temp": [10.0 + i for i in range(n_weeks)],
            "humidity": [50.0 + i for i in range(n_weeks)],
        }
    )


def test_block_values_match_a_hand_sum_and_mean():
    weekly = make_weekly(14)
    out = add_weather_blocks(weekly)
    t = 13  # last row: block 2 = weeks t-7..t-4 = indices 6..9, block 3 = t-11..t-8 = indices 2..5

    expected_rain_b2 = weekly["rain"].iloc[6:10].sum()
    expected_temp_b3 = weekly["temp"].iloc[2:6].mean()

    assert out["rain_b2"].iloc[t] == expected_rain_b2
    assert out["temp_b3"].iloc[t] == expected_temp_b3


def test_blocks_use_only_days_up_to_the_weeks_end():
    n_weeks = 20
    raw = make_raw(n_weeks)
    daily = make_daily(7 * n_weeks)
    before = add_weather_blocks(weekly_weather(daily, raw))

    for t in [5, 10, 15, 19]:
        end_date = raw.loc[t, "end_date"]
        changed_daily = daily.copy()
        future = changed_daily["date"] > end_date
        changed_daily.loc[future, "precipitation_sum"] = 9999.0
        changed_daily.loc[future, "temperature_2m_mean"] = 9999.0
        changed_daily.loc[future, "relative_humidity_2m_mean"] = 9999.0
        after = add_weather_blocks(weekly_weather(changed_daily, raw))

        pd.testing.assert_frame_equal(
            before.loc[:t, WEATHER_BLOCK_FEATURES].reset_index(drop=True),
            after.loc[:t, WEATHER_BLOCK_FEATURES].reset_index(drop=True),
        )


def test_missing_week_inside_a_block_makes_it_nan():
    weekly = make_weekly(14)
    missing = 5
    weekly.loc[missing, ["rain", "temp", "humidity"]] = np.nan
    out = add_weather_blocks(weekly)

    # Row 12's block 2 window is indices 5..8: includes the missing week -> NaN, not filled in.
    assert np.isnan(out["rain_b2"].iloc[12])
    assert np.isnan(out["temp_b2"].iloc[12])
    assert np.isnan(out["humidity_b2"].iloc[12])

    # Row 13's block 2 window is indices 6..9: doesn't touch the missing week -> a real value.
    assert pd.notna(out["rain_b2"].iloc[13])
    assert pd.notna(out["temp_b2"].iloc[13])
    assert pd.notna(out["humidity_b2"].iloc[13])


def test_fill_missing_weeks_nans_only_the_affected_blocks_and_logs(caplog):
    weekly = make_weekly(14)
    raw = make_raw(14)

    missing_idx = 5
    dropped_date = weekly.loc[missing_idx, "start_date"]
    broken = weekly.drop(index=missing_idx).reset_index(drop=True)

    with caplog.at_level(logging.WARNING):
        filled = fill_missing_weeks(broken, raw)

    assert "Colombo" in caplog.text
    assert str(dropped_date.date()) in caplog.text

    out = add_weather_blocks(filled)
    # Row 12's block 2 window is indices 5..8: covers the filled (NaN) week -> NaN.
    assert np.isnan(out["rain_b2"].iloc[12])
    # Row 13's block 2 window is indices 6..9: doesn't cover it -> the real hand sum, proving
    # the fill did not shift any later week onto the wrong position.
    expected_rain_b2 = weekly["rain"].iloc[6:10].sum()
    assert out["rain_b2"].iloc[13] == expected_rain_b2


def test_fill_missing_weeks_leaves_a_complete_frame_unchanged(caplog):
    n_weeks = 10
    raw = make_raw(n_weeks)
    weekly = weekly_weather(make_daily(7 * n_weeks), raw)

    with caplog.at_level(logging.WARNING):
        result = fill_missing_weeks(weekly, raw)

    assert caplog.text == ""
    pd.testing.assert_frame_equal(
        result, weekly.sort_values(["district", "start_date"]).reset_index(drop=True)
    )
