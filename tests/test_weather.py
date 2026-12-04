import pandas as pd
import pytest
import requests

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
            status_code = 200
            headers = {}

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


class Reply:
    """A minimal stand-in for requests.Response."""

    def __init__(self, status, retry_after=None):
        self.status_code = status
        self.headers = {"Retry-After": retry_after} if retry_after else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def fake_server(monkeypatch, replies):
    """requests.get returns the given replies in order; returns the list of calls made."""
    calls = []

    def fake_get(url, params, timeout):
        calls.append(url)
        return replies[len(calls) - 1]

    monkeypatch.setattr(dw.requests, "get", fake_get)
    return calls


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    calls = fake_server(monkeypatch, [Reply(429), Reply(503), Reply(200)])
    waits = []
    response = dw.get_with_retry("u", {}, sleep=waits.append)
    assert response.status_code == 200
    assert len(calls) == 3
    assert waits == [30, 60]  # exponential backoff


def test_retry_after_header_is_respected_and_capped(monkeypatch):
    fake_server(monkeypatch, [Reply(429, "7"), Reply(429, "9999"), Reply(200)])
    waits = []
    dw.get_with_retry("u", {}, sleep=waits.append)
    assert waits == [7, dw.MAX_WAIT_SECONDS]


def test_gives_up_after_the_last_attempt(monkeypatch):
    calls = fake_server(monkeypatch, [Reply(429)] * dw.ATTEMPTS)
    waits = []
    with pytest.raises(requests.HTTPError, match="429"):
        dw.get_with_retry("u", {}, sleep=waits.append)
    assert len(calls) == dw.ATTEMPTS
    assert len(waits) == dw.ATTEMPTS - 1  # no pointless wait after the final failure


def test_client_errors_are_not_retried(monkeypatch):
    calls = fake_server(monkeypatch, [Reply(400)])
    with pytest.raises(requests.HTTPError, match="400"):
        dw.get_with_retry("u", {}, sleep=lambda s: None)
    assert len(calls) == 1  # a bad request will not fix itself
