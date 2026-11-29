"""Tests for the forecast API."""

import pandas as pd
from fastapi.testclient import TestClient

from src.api import app, forecast_week
from src.features import FEATURES_CSV

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_areas_lists_all_26():
    response = client.get("/areas")
    assert response.status_code == 200
    assert len(response.json()) == 26


def test_forecast_for_known_area():
    response = client.get("/forecast/colombo")
    body = response.json()
    assert response.status_code == 200
    assert body["district"] == "Colombo"
    assert body["forecast_cases"] >= 0
    assert body["forecast_week_starting"] > body["based_on_week"]


def test_forecast_uses_a_fully_reported_week():
    df = pd.read_csv(FEATURES_CSV)
    complete = df[(df["district"] == "Colombo") & ~df["is_recent"]]
    body = client.get("/forecast/colombo").json()

    assert body["based_on_week"] == complete["start_date"].max()
    assert body["weeks_still_being_reported"] == 4


def test_unknown_area_returns_404():
    response = client.get("/forecast/atlantis")
    assert response.status_code == 404


def test_default_is_one_week_ahead():
    body = client.get("/forecast/colombo").json()
    assert body["weeks_ahead"] == 1


def test_forecast_four_weeks_ahead():
    body = client.get("/forecast/colombo?weeks_ahead=4").json()
    assert body["weeks_ahead"] == 4
    gap = pd.Timestamp(body["forecast_week_starting"]) - pd.Timestamp(body["based_on_week"])
    assert gap.days == 28
    assert body["forecast_cases"] >= 0


def test_unsupported_horizon_returns_422():
    assert client.get("/forecast/colombo?weeks_ahead=3").status_code == 422


def test_every_horizon_has_a_served_feature_set():
    from src.features import HORIZONS
    from src.train import SERVE

    assert sorted(SERVE) == sorted(HORIZONS)


def test_forecast_week_uses_the_real_label_week():
    row = pd.Series(
        {"start_date": pd.Timestamp("2025-12-20"), "target_h1_week": pd.Timestamp("2025-12-29")}
    )
    assert forecast_week(row, 1) == pd.Timestamp("2025-12-29")  # 9-day gap, not +7 days


def test_forecast_week_falls_back_when_the_label_week_is_missing():
    row = pd.Series({"start_date": pd.Timestamp("2026-09-07"), "target_h4_week": pd.NaT})
    assert forecast_week(row, 4) == pd.Timestamp("2026-09-07") + pd.Timedelta(weeks=4)
