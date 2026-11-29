import numpy as np
import pandas as pd

from src.features import WINDOW, add_weather_features, weekly_weather


def make_raw(n_weeks):
    starts = pd.date_range("2024-01-01", periods=n_weeks, freq="7D")
    return pd.DataFrame({"start_date": starts, "end_date": starts + pd.Timedelta(days=6)})


def make_daily(n_days, rain_per_day=1.0):
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "district": "Colombo",
            "date": dates,
            "precipitation_sum": rain_per_day,
            "temperature_2m_mean": 27.0,
            "relative_humidity_2m_mean": 80.0,
        }
    )


def test_week_sums_rain_and_averages_temperature():
    weekly = weekly_weather(make_daily(14), make_raw(2))
    assert list(weekly["rain"]) == [7.0, 7.0]
    assert list(weekly["temp"]) == [27.0, 27.0]


def test_partial_week_is_nan():
    weekly = weekly_weather(make_daily(10), make_raw(2))  # second week has only 3 days
    assert weekly["rain"].iloc[0] == 7.0
    assert np.isnan(weekly["rain"].iloc[1])


def test_one_null_daily_value_only_nans_that_variable():
    daily = make_daily(7)  # a full 7-day week, but one day's rain reading is missing
    daily.loc[3, "precipitation_sum"] = np.nan
    weekly = weekly_weather(daily, make_raw(1))

    assert np.isnan(weekly["rain"].iloc[0])
    assert weekly["temp"].iloc[0] == 27.0
    assert weekly["humidity"].iloc[0] == 80.0


def test_features_use_only_past_and_current_weeks():
    n = 3 * WINDOW
    weekly = weekly_weather(make_daily(7 * n), make_raw(n))
    before = add_weather_features(weekly)

    changed = weekly.copy()
    changed.loc[changed.index[-1], "rain"] = 999.0  # change only the LAST week
    after = add_weather_features(changed)

    # Every earlier week's features must be unchanged (no peeking into the future).
    pd.testing.assert_frame_equal(before.iloc[:-1], after.iloc[:-1])
    assert before["rain_recent"].iloc[-1] == 7.0 * WINDOW
    assert before["rain_before"].iloc[-1] == 7.0 * WINDOW
