"""Tests for baselines and time-series folds."""

import pandas as pd
import pytest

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


@pytest.mark.parametrize("horizon", [1, 2, 4])
def test_folds_purge_label_week_boundaries(horizon):
    test_start = pd.Timestamp("2022-01-03")
    on_boundary = test_start - pd.Timedelta(
        days=7 * horizon
    )  # its label lands exactly on test_start
    week_before = on_boundary - pd.Timedelta(days=7)  # its label lands one week earlier
    gap_start = pd.Timestamp("2021-12-23")  # irregular 9-day gap at the year boundary
    gap_label = gap_start + pd.Timedelta(days=9)

    train_rows = pd.DataFrame(
        {
            "start_date": [on_boundary, week_before, gap_start],
            "year": [2021, 2021, 2021],
            "target_week": [test_start, test_start - pd.Timedelta(weeks=1), gap_label],
        }
    )
    test_rows = pd.DataFrame({"start_date": [test_start], "year": [2022], "target_week": [pd.NaT]})
    df = pd.concat([train_rows, test_rows], ignore_index=True)

    for _year, train, test in time_series_folds(df, test_years=[2022]):
        assert (train["target_week"] < test["start_date"].min()).all()

    train = df[(df["year"] < 2022) & (df["target_week"] < test_start)]
    assert test_start not in train["target_week"].to_numpy()  # on-the-boundary label: dropped
    assert (test_start - pd.Timedelta(weeks=1)) in train[
        "target_week"
    ].to_numpy()  # week before: kept
    assert gap_label in train["target_week"].to_numpy()  # irregular 9-day gap: kept


def test_mae():
    assert mae(pd.Series([10, 20]), pd.Series([12, 16])) == 3
