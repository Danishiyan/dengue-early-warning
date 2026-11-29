"""Tests for the v1.4 variant B rain anomaly features (docs/EXPERIMENT_PLAN.md)."""

import pandas as pd

from src.anomalies import add_rain_anomalies
from src.train import cross_validate


def make_frame(district: str, dates: list[str], rain_b1: list[float]) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {
            "district": district,
            "start_date": pd.to_datetime(dates),
            "rain_b1": rain_b1,
            "rain_b2": [0.0] * n,
            "rain_b3": [0.0] * n,
        }
    )


def test_normals_and_train_anomalies_ignore_test_rows():
    train = make_frame("A", ["2021-01-04", "2022-01-03", "2023-01-02"], [10.0, 20.0, 30.0])
    test = make_frame("A", ["2024-01-01"], [5.0])

    out_train1, out_test1 = add_rain_anomalies(train, test)

    changed_test = test.copy()
    changed_test[["rain_b1", "rain_b2", "rain_b3"]] = 9999.0
    out_train2, out_test2 = add_rain_anomalies(train, changed_test)

    pd.testing.assert_frame_equal(out_train1, out_train2)
    assert not out_test1["rain_anom_b1"].equals(out_test2["rain_anom_b1"])


def test_anomaly_equals_rain_minus_the_hand_computed_train_mean():
    # 2021-01-04 and 2022-01-03 are both ISO week 1.
    train = make_frame("A", ["2021-01-04", "2022-01-03"], [10.0, 30.0])
    test = make_frame("A", ["2023-01-02"], [0.0])  # also week 1

    out_train, _ = add_rain_anomalies(train, test)
    hand_mean = (10.0 + 30.0) / 2

    assert out_train["rain_anom_b1"].iloc[0] == 10.0 - hand_mean
    assert out_train["rain_anom_b1"].iloc[1] == 30.0 - hand_mean


def test_inputs_are_not_modified():
    train = make_frame("A", ["2021-01-04", "2022-01-03"], [10.0, 30.0])
    test = make_frame("A", ["2023-01-02"], [5.0])
    train_before = train.copy()
    test_before = test.copy()

    add_rain_anomalies(train, test)

    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(test, test_before)


def test_cross_validate_default_matches_explicit_none_fold_transform():
    dates = pd.date_range("2018-01-05", periods=8 * 52, freq="7D")
    df = pd.DataFrame(
        {
            "year": dates.year,
            "start_date": dates,
            "target_week": dates + pd.Timedelta(weeks=1),
            "cases": range(len(dates)),
            "target": [v + 1 for v in range(len(dates))],
            "x": range(len(dates)),
        }
    )

    result_default = cross_validate(df, features=["x"])
    result_explicit_none = cross_validate(df, features=["x"], fold_transform=None)

    pd.testing.assert_frame_equal(result_default, result_explicit_none)


def test_two_areas_never_mix():
    dates = ["2021-01-04", "2022-01-03"]
    train = pd.concat(
        [make_frame("A", dates, [10.0, 20.0]), make_frame("B", dates, [1000.0, 2000.0])],
        ignore_index=True,
    )
    test = pd.concat(
        [make_frame("A", ["2023-01-02"], [5.0]), make_frame("B", ["2023-01-02"], [5.0])],
        ignore_index=True,
    )

    out_train1, out_test1 = add_rain_anomalies(train, test)

    train2 = train.copy()
    train2.loc[train2["district"] == "B", "rain_b1"] = -99999.0
    out_train2, out_test2 = add_rain_anomalies(train2, test)

    a_train = out_train1["district"] == "A"
    pd.testing.assert_series_equal(
        out_train1.loc[a_train, "rain_anom_b1"], out_train2.loc[a_train, "rain_anom_b1"]
    )

    a_test = out_test1["district"] == "A"
    pd.testing.assert_series_equal(
        out_test1.loc[a_test, "rain_anom_b1"], out_test2.loc[a_test, "rain_anom_b1"]
    )
