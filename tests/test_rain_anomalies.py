"""Tests for the v1.4 variant B rain anomaly features (docs/EXPERIMENT_PLAN.md)."""

import pandas as pd

from src.anomalies import RAIN_ANOMALY_FEATURES, add_rain_anomalies
from src.train import cross_validate


def make_frame(
    district: str, years: list[int], weeks: list[int], dates: list[str], rain_b1: list[float]
) -> pd.DataFrame:
    """A frame shaped like load_training_data's output: explicit source year/week_of_year
    columns (never recomputed from start_date), plus start_date itself for realism."""
    n = len(years)
    return pd.DataFrame(
        {
            "district": district,
            "year": years,
            "week_of_year": weeks,
            "start_date": pd.to_datetime(dates),
            "rain_b1": rain_b1,
            "rain_b2": [0.0] * n,
            "rain_b3": [0.0] * n,
        }
    )


def test_normals_and_train_anomalies_ignore_test_rows():
    train = make_frame(
        "A",
        [2021, 2022, 2023],
        [1, 1, 1],
        ["2021-01-04", "2022-01-03", "2023-01-02"],
        [10.0, 20.0, 30.0],
    )
    test = make_frame("A", [2024], [1], ["2024-01-01"], [5.0])

    out_train1, out_test1 = add_rain_anomalies(train, test)

    changed_test = test.copy()
    changed_test[["rain_b1", "rain_b2", "rain_b3"]] = 9999.0
    out_train2, out_test2 = add_rain_anomalies(train, changed_test)

    pd.testing.assert_frame_equal(out_train1, out_train2)
    assert not out_test1["rain_anom_b1"].equals(out_test2["rain_anom_b1"])


def test_anomaly_equals_rain_minus_the_hand_computed_leave_one_year_out_mean():
    # With only 2 training years at the same slot, each row's own year is left out, so its
    # normal is just the OTHER row's value.
    train = make_frame("A", [2021, 2022], [1, 1], ["2021-01-04", "2022-01-03"], [10.0, 30.0])
    test = make_frame("A", [2023], [1], ["2023-01-02"], [0.0])

    out_train, _ = add_rain_anomalies(train, test)

    assert out_train["rain_anom_b1"].iloc[0] == 10.0 - 30.0
    assert out_train["rain_anom_b1"].iloc[1] == 30.0 - 10.0


def test_leave_one_year_out_normal_for_training_rows_full_mean_for_test():
    train = make_frame(
        "A",
        [2021, 2022, 2023],
        [1, 1, 1],
        ["2021-01-04", "2022-01-03", "2023-01-02"],
        [10.0, 20.0, 30.0],
    )
    test = make_frame("A", [2024], [1], ["2024-01-01"], [0.0])

    out_train, out_test = add_rain_anomalies(train, test)

    # Row 0 (2021, rain=10): its own year is left out -> normal = mean(20, 30) = 25.
    assert out_train["rain_anom_b1"].iloc[0] == 10.0 - 25.0
    # Row 1 (2022, rain=20): normal = mean(10, 30) = 20.
    assert out_train["rain_anom_b1"].iloc[1] == 20.0 - 20.0
    # Row 2 (2023, rain=30): normal = mean(10, 20) = 15.
    assert out_train["rain_anom_b1"].iloc[2] == 30.0 - 15.0

    # The test row's own year (2024) is never a training year, so there is nothing to leave
    # out: its normal is the plain mean over all three training years.
    assert out_test["rain_anom_b1"].iloc[0] == 0.0 - 20.0


def test_training_row_anomaly_moves_by_exactly_its_own_rain_change():
    train = make_frame(
        "A",
        [2021, 2022, 2023],
        [1, 1, 1],
        ["2021-01-04", "2022-01-03", "2023-01-02"],
        [10.0, 20.0, 30.0],
    )
    test = make_frame("A", [2024], [1], ["2024-01-01"], [0.0])

    out_train1, _ = add_rain_anomalies(train, test)

    changed_train = train.copy()
    changed_train.loc[0, "rain_b1"] += 5.0
    out_train2, _ = add_rain_anomalies(changed_train, test)

    # Row 0's own year is excluded from its own normal, so its normal cannot move when its
    # own rain moves: its anomaly shifts by exactly the +5 change to its own rain value.
    assert out_train2["rain_anom_b1"].iloc[0] - out_train1["rain_anom_b1"].iloc[0] == 5.0


def test_inputs_are_not_modified():
    train = make_frame("A", [2021, 2022], [1, 1], ["2021-01-04", "2022-01-03"], [10.0, 30.0])
    test = make_frame("A", [2023], [1], ["2023-01-02"], [5.0])
    train_before = train.copy()
    test_before = test.copy()

    add_rain_anomalies(train, test)

    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(test, test_before)


def test_source_week_is_used_even_when_the_iso_week_disagrees():
    # 2024-12-30 is a Monday -> ISO week 1 of 2025, but its source reporting week is week 52
    # of source year 2024 (reporting weeks start on Saturday, ISO weeks on Monday). The
    # function must group by the explicit week_of_year/year columns, never by anything
    # recomputed from start_date.
    late_dec = make_frame("A", [2024], [52], ["2024-12-30"], [100.0])
    earlier_week52 = make_frame("A", [2023], [52], ["2023-12-23"], [50.0])
    train = pd.concat([late_dec, earlier_week52], ignore_index=True)
    test = make_frame("A", [2025], [52], ["2025-01-04"], [0.0])

    out_train, out_test = add_rain_anomalies(train, test)

    # late_dec's own source year (2024) is excluded from its own normal -> normal = 50.
    row = out_train[out_train["year"] == 2024]
    assert row["rain_anom_b1"].iloc[0] == 100.0 - 50.0
    # Test normal = mean(100, 50) = 75, unaffected by any ISO-week grouping.
    assert out_test["rain_anom_b1"].iloc[0] == 0.0 - 75.0


def test_leave_one_year_out_uses_the_source_year_not_the_calendar_year():
    # This row's start_date falls in calendar year 2023, but its source year is 2024 (a
    # reporting-week edge case near the year boundary). Leave-one-year-out must exclude it
    # from source year 2024, not from calendar year 2023.
    train = pd.concat(
        [
            make_frame("A", [2022], [1], ["2022-01-03"], [10.0]),
            make_frame("A", [2023], [1], ["2023-01-02"], [20.0]),
            make_frame("A", [2024], [1], ["2023-12-31"], [30.0]),
        ],
        ignore_index=True,
    )
    test = make_frame("A", [2025], [1], ["2025-01-06"], [0.0])

    out_train, _ = add_rain_anomalies(train, test)

    # Source year 2024's row is excluded from its own normal -> normal = mean(10, 20) = 15.
    row_2024 = out_train[out_train["year"] == 2024]
    assert row_2024["rain_anom_b1"].iloc[0] == 30.0 - 15.0

    # Source year 2023's row is excluded from its own normal -> normal = mean(10, 30) = 20.
    row_2023 = out_train[out_train["year"] == 2023]
    assert row_2023["rain_anom_b1"].iloc[0] == 20.0 - 20.0


def test_a_53_week_year_counts_once_in_the_normal():
    train = pd.concat(
        [
            make_frame("A", [2020], [52], ["2020-12-21"], [100.0]),  # week 52 of 2020
            make_frame("A", [2020], [52], ["2020-12-28"], [200.0]),  # week 53, folded into 52
            make_frame("A", [2021], [52], ["2021-12-20"], [50.0]),
        ],
        ignore_index=True,
    )
    test = make_frame("A", [2024], [52], ["2024-12-23"], [0.0])

    _, out_test = add_rain_anomalies(train, test)

    # 2020's two rows collapse into one mean (150) before averaging across years:
    # mean(150, 50) = 100, not mean(100, 200, 50) = 116.67.
    assert out_test["rain_anom_b1"].iloc[0] == 0.0 - 100.0


def test_returned_frames_keep_every_input_column_plus_only_the_anomaly_columns():
    train = make_frame("A", [2021], [1], ["2021-01-04"], [10.0])
    test = make_frame("A", [2022], [1], ["2022-01-03"], [5.0])

    out_train, out_test = add_rain_anomalies(train, test)

    assert list(out_train.columns) == [*train.columns, *RAIN_ANOMALY_FEATURES]
    assert list(out_test.columns) == [*test.columns, *RAIN_ANOMALY_FEATURES]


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
    result_explicit_none_years = cross_validate(
        df, features=["x"], fold_transform=None, test_years=None
    )

    pd.testing.assert_frame_equal(result_default, result_explicit_none)
    pd.testing.assert_frame_equal(result_default, result_explicit_none_years)


def test_two_areas_never_mix():
    train = pd.concat(
        [
            make_frame("A", [2021, 2022], [1, 1], ["2021-01-04", "2022-01-03"], [10.0, 20.0]),
            make_frame("B", [2021, 2022], [1, 1], ["2021-01-04", "2022-01-03"], [1000.0, 2000.0]),
        ],
        ignore_index=True,
    )
    test = pd.concat(
        [
            make_frame("A", [2023], [1], ["2023-01-02"], [5.0]),
            make_frame("B", [2023], [1], ["2023-01-02"], [5.0]),
        ],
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
