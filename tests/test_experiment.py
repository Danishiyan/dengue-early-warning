import mlflow
import pandas as pd

from src.experiment import (
    EXPERIMENT,
    log_results,
    macro_mae,
    outbreak_threshold,
    pick_best_baseline,
    weather_wins,
)


def test_log_results_creates_one_run_per_method(tmp_path):
    results = pd.DataFrame(
        {"baseline_last_week": [10.0, 12.0], "model": [9.0, 11.0]},
        index=pd.Index([2024, 2025], name="test_year"),
    )
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    params = {
        "baseline_last_week": {"rule": "next week = this week"},
        "model": {"loss": "absolute_error"},
    }

    run_ids = log_results(results, params, uri, tmp_path / "artifacts")

    assert set(run_ids) == {"baseline_last_week", "model"}
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT])
    model_run = runs[runs["run_id"] == run_ids["model"]].iloc[0]
    assert model_run["metrics.mae_avg"] == 10.0
    assert model_run["metrics.mae_2025"] == 11.0
    assert model_run["params.loss"] == "absolute_error"
    assert model_run["tags.version"] == "v1"

    baseline_run = runs[runs["run_id"] == run_ids["baseline_last_week"]].iloc[0]
    assert "params.loss" not in runs.columns or pd.isna(baseline_run["params.loss"])


def test_weather_rule_rejects_the_v1_1_result():
    v1 = pd.Series([6.8, 10.9, 18.1, 9.5, 8.2])
    v2 = pd.Series([6.9, 11.0, 17.7, 9.3, 8.2])  # 0.75% lower, 2 of 5 years
    assert not weather_wins(v1, v2)


def test_weather_rule_accepts_a_clear_win():
    v1 = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0])
    v2 = pd.Series([9.5, 9.6, 9.7, 10.1, 9.8])  # 2.6% lower, 4 of 5 years
    assert weather_wins(v1, v2)


def test_weather_rule_needs_both_conditions():
    v1 = pd.Series([10.0] * 5)
    big_one_year = pd.Series([5.0, 10.1, 10.1, 10.1, 10.1])  # big average gain, 1 year
    assert not weather_wins(v1, big_one_year)


def test_weather_rule_uses_unrounded_mae_for_years_better():
    v1 = pd.Series([10.04] * 5)
    v2 = pd.Series([10.01] * 5)
    # Rounded to 0.1 cases both are 10.0, a tie in every year; unrounded, v2 is better every year.
    assert round(v1[0], 1) == round(v2[0], 1)
    rule = {"min_gain": 0.0, "min_years_better": 5}
    assert weather_wins(v1, v2, rule)


def test_pick_best_baseline_picks_the_lowest_mae():
    means = pd.Series({"persistence": 10.0, "rolling_level": 7.5, "seasonal_naive": 9.0})
    name, value = pick_best_baseline(means)
    assert name == "rolling_level"
    assert value == 7.5


def test_macro_mae_gives_each_area_equal_weight():
    # Area A: 1 row, error 10. Area B: 9 rows, error 0. A plain (non-macro) MAE would be
    # dominated by B's 9 rows and come out near 1.0; macro-MAE weighs the two areas equally.
    test = pd.DataFrame(
        {
            "district": ["A", *["B"] * 9],
            "target": [10, *[0] * 9],
            "pred": [0] * 10,
        }
    )
    assert macro_mae(test, "pred") == 5.0


def test_outbreak_threshold_uses_training_rows_only():
    # outbreak_threshold takes only the training rows, so an extreme test-year value (9999,
    # never passed in here) cannot raise the threshold the way it would if test rows leaked in.
    train = pd.DataFrame({"district": ["A"] * 10, "target": range(10)})
    expected = train["target"].quantile(0.9)

    assert outbreak_threshold(train)["A"] == expected
    assert outbreak_threshold(train)["A"] < 9999
