"""Tests for baselines and time-series folds."""

import pandas as pd

from src.baselines import add_baselines, mae, time_series_folds


def make_data() -> pd.DataFrame:
    """One area, 60 weeks, cases = week number (0..59)."""
    start_date = pd.date_range("2020-01-06", periods=60, freq="7D")
    return pd.DataFrame(
        {
            "district": "A",
            "year": [2020] * 30 + [2021] * 30,
            "start_date": start_date,
            "target_week": start_date + pd.Timedelta(weeks=1),
            "cases": range(60),
        }
    )


def test_baseline_predictions():
    out = add_baselines(make_data())
    row = out.iloc[55]

    assert row["pred_last_week"] == 55
    assert row["pred_mean_4"] == (52 + 53 + 54 + 55) / 4
    assert row["pred_last_year"] == 55 - 51


def test_folds_never_train_on_the_future():
    for year, train, test in time_series_folds(make_data(), test_years=[2021]):
        assert train["year"].max() < year
        assert (test["year"] == year).all()


def test_folds_never_train_on_labels_from_the_test_year():
    weeks = pd.date_range("2021-11-01", "2022-12-26", freq="7D")
    df = pd.DataFrame({"start_date": weeks, "year": weeks.year})
    df["target_week"] = df["start_date"] + pd.Timedelta(weeks=4)
    for _year, train, test in time_series_folds(df, test_years=[2022]):
        assert train["target_week"].max() < test["start_date"].min()
        assert len(train) > 0


def test_mae():
    assert mae(pd.Series([10, 20]), pd.Series([12, 16])) == 3
