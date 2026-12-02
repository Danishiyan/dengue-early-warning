"""Tests for v1.4 variant selection (piece 3) and the final test (piece 4) (EXPERIMENT_PLAN.md)."""

import pandas as pd
import pytest

from src.anomalies import add_rain_anomalies
from src.train import FEATURE_SETS
from src.weather_followup import (
    final_test,
    pick_variant,
    read_chosen_variant,
    run_final_test,
    run_selection,
    select_variant,
)


def test_b_is_chosen_only_when_strictly_lower():
    assert pick_variant(10.0, 9.0) == "B"


def test_a_tie_goes_to_a():
    assert pick_variant(10.0, 10.0) == "A"


def test_a_is_chosen_when_lower():
    assert pick_variant(9.0, 10.0) == "A"


def test_manual_reproduction_preserves_official_results(monkeypatch, tmp_path):
    official = tmp_path / "reports"
    official.mkdir()
    names = ["v14_final.csv", "v14_outbreak.csv"]
    for name in names:
        (official / name).write_text("official record\n")
    reproduction = tmp_path / "reproduction"
    reproduction.mkdir()
    monkeypatch.setattr("src.weather_followup.REPORTS_DIR", official)
    monkeypatch.setattr("src.weather_followup.tempfile.mkdtemp", lambda prefix: str(reproduction))
    series = pd.Series({year: 10.0 for year in range(2021, 2026)})
    monkeypatch.setattr(
        "src.weather_followup.final_test",
        lambda h: dict(
            variant="A",
            v1=series,
            chosen=series,
            v1_outbreak=series,
            chosen_outbreak=series,
            gain_pct=0.0,
            years_better=0,
            passes=False,
        ),
    )

    assert run_final_test() == reproduction

    for name in names:
        assert (official / name).read_text() == "official record\n"
        assert len(pd.read_csv(reproduction / name)) == 6


def test_select_variant_rejects_a_final_test_year():
    with pytest.raises(ValueError, match="pre-registered validation years"):
        select_variant(1, validation_years=[2021])


def test_select_variant_rejects_a_partial_year_list():
    with pytest.raises(ValueError, match="pre-registered validation years"):
        select_variant(1, validation_years=[2019])


def test_select_variant_rejects_non_finite_mae(monkeypatch):
    def fake_cross_validate(data, features, fold_transform=None, test_years=None):
        years = pd.Index([2016, 2017, 2018, 2019, 2020], name="test_year")
        model_mae = [1.0, 1.0, float("nan"), 1.0, 1.0]
        return pd.DataFrame({"baseline_last_week": 1.0, "model": model_mae}, index=years)

    monkeypatch.setattr("src.weather_followup.cross_validate", fake_cross_validate)
    monkeypatch.setattr("src.weather_followup.load_training_data", lambda h: pd.DataFrame())

    with pytest.raises(ValueError, match="non-finite MAE"):
        select_variant(1)


def test_run_selection_never_evaluates_years_2021_or_later(monkeypatch, tmp_path):
    seen_years = []

    def fake_cross_validate(data, features, fold_transform=None, test_years=None):
        seen_years.extend(test_years)
        idx = pd.Index(test_years, name="test_year")
        return pd.DataFrame({"baseline_last_week": 1.0, "model": 1.0}, index=idx)

    monkeypatch.setattr("src.weather_followup.cross_validate", fake_cross_validate)
    monkeypatch.setattr("src.weather_followup.load_training_data", lambda h: pd.DataFrame())
    monkeypatch.setattr("src.weather_followup.SELECTION_CSV", tmp_path / "v14_selection.csv")

    run_selection()

    assert seen_years  # sanity: cross_validate was actually called
    assert max(seen_years) < 2021


def make_selection_file(tmp_path, horizon: int, chosen: str) -> pd.DataFrame:
    path = tmp_path / "v14_selection.csv"
    pd.DataFrame(
        [
            {"horizon": horizon, "variant": "A", "chosen": chosen == "A"},
            {"horizon": horizon, "variant": "B", "chosen": chosen == "B"},
        ]
    ).to_csv(path, index=False)
    return path


def test_read_chosen_variant_reads_the_selection_file(tmp_path):
    path = make_selection_file(tmp_path, horizon=1, chosen="B")
    assert read_chosen_variant(1, selection_path=path) == "B"


def test_read_chosen_variant_fails_if_the_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_chosen_variant(1, selection_path=tmp_path / "missing.csv")


def test_final_test_uses_the_chosen_variant_with_its_fold_transform_and_weather_wins(
    tmp_path, monkeypatch
):
    selection_path = make_selection_file(tmp_path, horizon=1, chosen="B")
    monkeypatch.setattr("src.weather_followup.SELECTION_CSV", selection_path)
    monkeypatch.setattr("src.weather_followup.load_training_data", lambda h: pd.DataFrame())

    cv_calls = []

    def fake_cross_validate(data, features, fold_transform=None, test_years=None):
        cv_calls.append({"features": features, "fold_transform": fold_transform})
        years = pd.Index([2021, 2022, 2023, 2024, 2025], name="test_year")
        # First call is v1 (MAE 10 every year); second is the chosen variant, beating v1 by
        # exactly a 3% gain in all 5 years -- enough to pass weather_wins (min_gain 0.02,
        # min_years_better 3).
        model_mae = [10.0] * 5 if len(cv_calls) == 1 else [9.7] * 5
        return pd.DataFrame({"baseline_last_week": 1.0, "model": model_mae}, index=years)

    outbreak_calls = []

    def fake_outbreak_mae_by_year(data, features, fold_transform=None):
        outbreak_calls.append({"features": features, "fold_transform": fold_transform})
        return pd.Series({y: 1.0 for y in [2021, 2022, 2023, 2024, 2025]})

    monkeypatch.setattr("src.weather_followup.cross_validate", fake_cross_validate)
    monkeypatch.setattr("src.weather_followup.outbreak_mae_by_year", fake_outbreak_mae_by_year)

    result = final_test(1)

    assert result["variant"] == "B"
    assert result["years_better"] == 5
    assert result["passes"] is True  # decided by the real weather_wins, not reimplemented here

    # cross_validate: v1 gets no transform; the chosen v3b gets add_rain_anomalies.
    assert cv_calls[0]["features"] == FEATURE_SETS["v1"]
    assert cv_calls[0]["fold_transform"] is None
    assert cv_calls[1]["features"] == FEATURE_SETS["v3b"]
    assert cv_calls[1]["fold_transform"] is add_rain_anomalies

    # outbreak_mae_by_year: the same fold transform rule applies in this second MAE path.
    assert outbreak_calls[0]["fold_transform"] is None
    assert outbreak_calls[1]["fold_transform"] is add_rain_anomalies


def test_final_test_uses_variant_a_with_no_fold_transform(tmp_path, monkeypatch):
    selection_path = make_selection_file(tmp_path, horizon=1, chosen="A")
    monkeypatch.setattr("src.weather_followup.SELECTION_CSV", selection_path)
    monkeypatch.setattr("src.weather_followup.load_training_data", lambda h: pd.DataFrame())

    cv_calls = []

    def fake_cross_validate(data, features, fold_transform=None, test_years=None):
        cv_calls.append({"features": features, "fold_transform": fold_transform})
        years = pd.Index([2021, 2022, 2023, 2024, 2025], name="test_year")
        return pd.DataFrame({"baseline_last_week": 1.0, "model": [10.0] * 5}, index=years)

    monkeypatch.setattr("src.weather_followup.cross_validate", fake_cross_validate)
    monkeypatch.setattr(
        "src.weather_followup.outbreak_mae_by_year",
        lambda data, features, fold_transform=None: pd.Series(
            {y: 1.0 for y in [2021, 2022, 2023, 2024, 2025]}
        ),
    )

    result = final_test(1)

    assert result["variant"] == "A"
    assert cv_calls[1]["features"] == FEATURE_SETS["v3a"]
    assert cv_calls[1]["fold_transform"] is None
