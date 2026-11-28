import pandas as pd
import pytest

from src import download_weather as dw


def test_config_points_are_all_in_sri_lanka():
    locations = dw.WEATHER["locations"]
    assert len(locations) == 26
    dw.check_locations(locations)  # raises if any point is outside


def test_point_outside_sri_lanka_is_rejected():
    with pytest.raises(ValueError, match="Matara"):
        dw.check_locations({"Colombo": [6.94, 79.85], "Matara": [-8.58, 116.12]})


def test_area_names_must_match_dengue_data(tmp_path):
    raw = tmp_path / "raw.csv"
    pd.DataFrame({"district": ["Colombo", "Kandy"]}).to_csv(raw, index=False)
    dw.check_area_names({"Colombo": [6.9, 79.9], "Kandy": [7.3, 80.6]}, raw)
    with pytest.raises(ValueError, match="Kandy"):
        dw.check_area_names({"Colombo": [6.9, 79.9], "Kandi": [7.3, 80.6]}, raw)


def test_fetch_weather_labels_each_area(monkeypatch):
    def fake_get(url, params, timeout):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                day = {
                    "time": ["2026-01-01"],
                    "precipitation_sum": [1.0],
                    "temperature_2m_mean": [27.0],
                    "relative_humidity_2m_mean": [80.0],
                }
                return [{"daily": day}, {"daily": {**day, "precipitation_sum": [9.0]}}]

        return FakeResponse()

    monkeypatch.setattr(dw.requests, "get", fake_get)
    df = dw.fetch_weather(
        {"Colombo": [6.9, 79.9], "Kandy": [7.3, 80.6]}, pd.Timestamp("2026-01-01")
    )
    assert list(df["district"]) == ["Colombo", "Kandy"]
    assert list(df["precipitation_sum"]) == [1.0, 9.0]
