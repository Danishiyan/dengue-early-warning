import numpy as np
import pandas as pd
import pytest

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


@pytest.mark.parametrize("n_days", [6, 7])
def test_duplicate_day_cannot_hide_missing_day_or_inflate_complete_week(n_days, caplog):
    daily = make_daily(n_days)
    duplicate = daily.iloc[[0]].copy()
    duplicate["precipitation_sum"] = 100.0
    daily = pd.concat([daily, duplicate], ignore_index=True)
    original = daily.copy(deep=True)

    weekly = weekly_weather(daily, make_raw(1))

    assert weekly[["rain", "temp", "humidity"]].isna().all().all()
    assert "duplicate weather rows" in caplog.text
    pd.testing.assert_frame_equal(daily, original)


def test_duplicate_day_does_not_affect_other_areas_or_later_weeks():
    colombo = make_daily(14)
    kandy = colombo.assign(district="Kandy")
    daily = pd.concat([colombo, colombo.iloc[[0]], kandy], ignore_index=True)

    weekly = weekly_weather(daily, make_raw(2)).set_index(["district", "start_date"])

    assert weekly.loc[("Colombo", pd.Timestamp("2024-01-01"))].isna().all()
    assert weekly.loc[("Colombo", pd.Timestamp("2024-01-08")), "rain"] == 7.0
    assert (weekly.loc["Kandy", "rain"] == 7.0).all()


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
