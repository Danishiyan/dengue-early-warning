import numpy as np
import pandas as pd
import pytest

import src.alerts as alerts


def test_threshold_ties_stay_lower_and_high_takes_priority():
    np.testing.assert_array_equal(alerts.alert_levels([0, 10, 11, 20, 21], 10, 20), [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(alerts.alert_levels([5, 6], 5, 5), [0, 2])


@pytest.mark.parametrize("values,medium,high", [([np.nan], 1, 2), ([1], 3, 2), ([-1], 1, 2)])
def test_invalid_levels_fail(values, medium, high):
    with pytest.raises(ValueError):
        alerts.alert_levels(values, medium, high)


def test_lead_days_subtracts_reporting_delay_and_uses_actual_dates():
    origin = pd.to_datetime(["2020-01-01"] * 4)
    target = pd.to_datetime(["2020-01-08", "2020-01-15", "2020-01-29", "2020-01-31"])
    assert alerts.lead_days(origin, target).tolist() == [-21, -14, 0, 2]


def test_late_true_positive_does_not_count_as_early_warning():
    result = alerts.alert_metrics([2, 2, 0, 0], [2, 0, 2, 0], [0, 7, -7, 7])
    assert (
        result["true_positive"]
        == result["false_positive"]
        == result["false_negative"]
        == result["true_negative"]
        == 1
    )
    assert result["precision"] == result["recall"] == result["f1"] == 0.5
    assert result["timely_true_positive"] == result["timely_recall"] == 0
    assert result["timely_high_fraction"] == 0
    assert sum(v for k, v in result.items() if k.startswith("actual_") and "_predicted_" in k) == 4


def test_absent_events_have_undefined_ratios():
    result = alerts.alert_metrics([0, 1], [0, 1], [1, 1])
    assert np.isnan(result["precision"]) and np.isnan(result["recall"]) and np.isnan(result["f1"])
    assert np.isnan(result["timely_high_fraction"])


def test_final_years_are_locked_out():
    with pytest.raises(ValueError, match="2016"):
        alerts.validate_alerts(pd.DataFrame(), 1, years=[2021])


def test_alert_thresholds_and_model_fit_never_see_evaluation_labels(monkeypatch):
    rows = []
    for year in range(2015, 2021):
        rows.append(
            dict(
                year=year,
                district="A",
                cases=100.0,
                target=float(year - 2010),
                start_date=pd.Timestamp(year, 1, 1),
                target_week=pd.Timestamp(year, 1, 8),
            )
        )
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
    fits = []

    class Model:
        def fit(self, x, y):
            fits.append(list(y))
            return self

        def predict(self, x):
            return np.full(len(x), 6.0)

    monkeypatch.setattr(alerts, "make_model", Model)
    monkeypatch.setitem(alerts.FEATURE_SETS, "v1", ["cases"])
    summary, areas = alerts.validate_alerts(pd.DataFrame(rows), 1)
    assert fits[0] == [5.0]  # target 999 is purged; evaluation target 6 never fits
    first = summary[(summary.year == 2016) & (summary.method == "model")].iloc[0]
    assert first.true_positive == 1  # training threshold=5, rather than evaluation target 6
    assert first.timely_true_positive == 0
    assert len(summary) == len(areas) == 10
