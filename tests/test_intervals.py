import numpy as np
import pandas as pd
import pytest

import src.intervals as intervals
from src.intervals import corrected_bounds, interval_metrics, validate_horizon


def test_metrics_penalize_misses_and_include_endpoints():
    result = interval_metrics([0, 5, 12], [0, 2, 4], [2, 5, 8])
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["mean_width"] == 3
    assert result["interval_score"] == pytest.approx((2 + 3 + 44) / 3)


def test_crossings_and_negative_bounds_are_corrected_before_scoring():
    lower, upper, crossed = corrected_bounds([5, -5], [2, -1])
    np.testing.assert_array_equal(lower, [2, 0])
    np.testing.assert_array_equal(upper, [5, 0])
    np.testing.assert_array_equal(crossed, [True, False])
    assert interval_metrics([3, 0], [5, -5], [2, -1])["coverage"] == 1


@pytest.mark.parametrize("lower,upper", [([], []), ([1], [1, 2]), ([np.nan], [1]), ([0], [np.inf])])
def test_invalid_bounds_fail(lower, upper):
    with pytest.raises(ValueError):
        corrected_bounds(lower, upper)


def test_invalid_target_fails():
    with pytest.raises(ValueError):
        interval_metrics([-1], [0], [2])


def test_final_years_are_locked_out():
    with pytest.raises(ValueError, match="2016"):
        validate_horizon(pd.DataFrame(), 1, years=[2021])


def test_empty_fold_fails():
    data = pd.DataFrame(
        {
            "year": [2015],
            "start_date": pd.to_datetime(["2015-01-01"]),
            "target_week": pd.to_datetime(["2015-01-08"]),
        }
    )
    with pytest.raises(ValueError, match="Empty"):
        validate_horizon(data, 1)


def test_validation_purges_future_labels_and_keeps_baseline_training_only(monkeypatch):
    rows = []
    for year in range(2015, 2021):
        for area in ["A", "B"]:
            rows.append(
                dict(
                    year=year,
                    district=area,
                    cases=float(year - 2010),
                    target=float(year - 2010),
                    start_date=pd.Timestamp(year, 1, 1),
                    target_week=pd.Timestamp(year, 1, 8),
                )
            )
    # A prior-year row whose label falls in validation must never enter that fold's fit.
    rows.append(
        dict(
            year=2015,
            district="A",
            cases=999.0,
            target=999.0,
            start_date=pd.Timestamp("2015-12-28"),
            target_week=pd.Timestamp("2016-01-04"),
        )
    )
    data = pd.DataFrame(rows)
    seen = []

    class Model:
        def set_params(self, **kwargs):
            self.q = kwargs["quantile"]
            assert kwargs["loss"] == "quantile"
            return self

        def fit(self, x, y):
            seen.append(list(y))
            return self

        def predict(self, x):
            return np.full(len(x), 0 if self.q == 0.1 else 20)

    monkeypatch.setattr("src.intervals.make_model", Model)
    monkeypatch.setitem(intervals.FEATURE_SETS, "v1", ["cases"])
    summary, areas = validate_horizon(data, 1)
    assert 999 not in seen[0] and 999 not in seen[1]
    first = summary[(summary.year == 2016) & (summary.method == "historical_range")].iloc[0]
    assert first.mean_width == 0  # each area's only eligible training target is 5
    assert first.coverage == 0  # validation target is 6; it did not enter the baseline
    assert len(summary) == 10 and len(areas) == 20
    assert set(summary.year) == set(range(2016, 2021))


def test_calibration_rank_uses_finite_sample_correction():
    # n=5 -> ceil(6*0.8)=5, so use the largest score, not an interpolated percentile.
    assert intervals.calibration_margin([0, 1, 2, 3, 4], [0] * 5, [0] * 5) == 4
    assert intervals.calibration_margin([5] * 5, [0] * 5, [10] * 5) == 0


def test_calibration_rejects_too_small_sample():
    with pytest.raises(ValueError, match="Too few"):
        intervals.calibration_margin([1, 2, 3], [0] * 3, [0] * 3)


def test_calibration_split_purges_labels_at_boundary():
    data = pd.DataFrame(
        {
            "year": [2013, 2014, 2014, 2015],
            "start_date": pd.to_datetime(["2013-01-01", "2014-01-01", "2014-12-28", "2015-01-01"]),
            "target_week": pd.to_datetime(["2013-01-08", "2014-01-08", "2015-01-01", "2015-01-08"]),
        }
    )
    fit, calibration = intervals.calibration_split(data, 2016)
    assert list(fit.index) == [0, 1]
    assert list(calibration.index) == [3]
    assert fit.target_week.max() < calibration.start_date.min()


def test_calibrated_validation_fits_once_and_never_uses_calibration_labels(monkeypatch):
    rows = []
    for year in range(2014, 2021):
        for day in range(1, 6):
            rows.append(
                dict(
                    year=year,
                    district="A",
                    cases=year,
                    target=float(year - 2010),
                    start_date=pd.Timestamp(year, 1, day),
                    target_week=pd.Timestamp(year, 1, day + 7),
                )
            )
    fits = []

    class Model:
        def set_params(self, **kwargs):
            return self

        def fit(self, x, y):
            fits.append(list(y))
            return self

        def predict(self, x):
            return np.zeros(len(x))

    monkeypatch.setattr(intervals, "make_model", Model)
    monkeypatch.setitem(intervals.FEATURE_SETS, "v1", ["cases"])
    summary, areas = validate_horizon(pd.DataFrame(rows), 1, calibrate=True)
    assert len(fits) == 10  # two models per year, no refitting on calibration data
    assert fits[0] == [4.0] * 5 and fits[1] == [4.0] * 5
    first = summary[(summary.year == 2016) & (summary.method == "calibrated")].iloc[0]
    assert first.calibration_count == 5
    assert first.calibration_margin == 5  # target 5 from 2015; never target 6 from 2016
    assert first.coverage == 0
    assert first.mean_width == 5
    assert len(summary) == 15 and len(areas) == 15


def test_rolling_uses_only_available_labels_and_expires_old_scores():
    issue = pd.Timestamp("2020-08-01")
    history = pd.DataFrame(
        {
            "available_at": [issue - pd.Timedelta(days=d) for d in [183, 182, 3, 2, 1, 0, -1]],
            "target": [999, 1, 2, 3, 4, 999, 999],
            "lower": 0.0,
            "upper": 0.0,
        }
    )
    margin, count = intervals.rolling_margins(history, pd.Series([issue]))
    assert margin.tolist() == [4.0] and count.tolist() == [4]
    changed = history.copy()
    changed.loc[changed.available_at >= issue, "target"] = 1e8
    changed.loc[changed.available_at < issue - pd.Timedelta(days=182), "target"] = 1e8
    later_margin, _ = intervals.rolling_margins(changed, pd.Series([issue]))
    np.testing.assert_array_equal(margin, later_margin)


def test_rolling_target_enters_only_after_reporting_delay():
    issue = pd.Timestamp("2020-08-01")
    history = pd.DataFrame(
        {
            "available_at": [issue - pd.Timedelta(days=1)] * 4 + [issue],
            "target": [0.0] * 4 + [100.0],
            "lower": 0.0,
            "upper": 0.0,
        }
    )
    margins, counts = intervals.rolling_margins(
        history, pd.Series([issue, issue + pd.Timedelta(days=1)])
    )
    assert margins.tolist() == [0.0, 100.0]
    assert counts.tolist() == [4, 5]


def test_rolling_fails_with_too_few_mature_labels():
    history = pd.DataFrame(
        {
            "available_at": pd.to_datetime(["2020-01-01"]),
            "target": [1.0],
            "lower": [0.0],
            "upper": [2.0],
        }
    )
    with pytest.raises(ValueError, match="Too few available"):
        intervals.rolling_margins(history, pd.Series(pd.to_datetime(["2020-01-02"])))


def screening_tables():
    summary, areas = [], []
    for horizon in [1, 2, 4]:
        for year in intervals.VALIDATION_YEARS:
            for method in ["quantile", "rolling"]:
                summary.append(
                    dict(
                        horizon=horizon,
                        year=year,
                        method=method,
                        coverage=0.8,
                        mean_width=10.0,
                        interval_score=12.0,
                        outbreak_coverage=0.7,
                    )
                )
            areas.append(
                dict(horizon=horizon, year=year, method="rolling", district="A", coverage=0.8)
            )
    return pd.DataFrame(summary), pd.DataFrame(areas)


def test_screen_requires_all_criteria_even_if_mean_coverage_passes():
    summary, areas = screening_tables()
    assert intervals.screen_rolling(summary, areas, {"A"}).candidate.all()
    summary.loc[
        (summary.horizon == 4) & (summary.method == "rolling") & (summary.year == 2017), "coverage"
    ] = 0.6
    decision = intervals.screen_rolling(summary, areas, {"A"}).set_index("horizon").loc[4]
    assert not decision.candidate and not decision.year_coverage_ok


def test_screen_rejects_empty_outbreaks_and_wide_ranges():
    summary, areas = screening_tables()
    summary.loc[(summary.horizon == 1) & (summary.method == "rolling"), "outbreak_coverage"] = (
        np.nan
    )
    summary.loc[(summary.horizon == 2) & (summary.method == "rolling"), "mean_width"] = 16.0
    result = intervals.screen_rolling(summary, areas, {"A"}).set_index("horizon")
    assert not result.loc[1, "outbreak_coverage_ok"]
    assert not result.loc[2, "width_ok"]
    assert result.loc[4, "candidate"]


def test_screen_rejects_incomplete_area_years():
    summary, areas = screening_tables()
    with pytest.raises(ValueError, match="every validation year for each area"):
        intervals.screen_rolling(summary, areas.iloc[1:], {"A"})


def test_screen_rejects_nonfinite_year_metrics():
    summary, areas = screening_tables()
    summary.loc[0, "coverage"] = np.nan
    with pytest.raises(ValueError, match="finite result"):
        intervals.screen_rolling(summary, areas, {"A"})


def test_screen_rejects_a_missing_area():
    summary, areas = screening_tables()
    with pytest.raises(ValueError, match="missing: \\['B'\\]"):
        intervals.screen_rolling(summary, areas, {"A", "B"})
