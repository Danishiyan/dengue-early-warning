"""Tests for the forecast API."""

import csv
import re

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import (
    RATE_LIMIT,
    STATIC_DIR,
    Forecast,
    app,
    data_last_week,
    forecast_week,
    reset_rate_limit,
)
from src.config import PROJECT_ROOT, load_config
from src.features import FEATURES_CSV

client = TestClient(app)

# The rate limiter's fixed window is keyed on the real clock, so a minute boundary crossed
# mid-test would reset the count and make these tests flaky. Freeze it instead.
FROZEN = 1_800_000_000.0


@pytest.fixture(autouse=True)
def _freeze_clock(monkeypatch):
    monkeypatch.setattr("src.api.now", lambda: FROZEN)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    reset_rate_limit()
    yield
    reset_rate_limit()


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
    skipped = df.loc[df["is_recent"], "start_date"].nunique()
    assert body["weeks_still_being_reported"] == skipped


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


def test_forecast_four_weeks_ahead_serves_the_v14_weather_variant():
    """configs/config.yaml model.serve.4 is v3a (v1.4 final test passed, see EXPERIMENT_PLAN.md)."""
    body = client.get("/forecast/colombo?weeks_ahead=4").json()
    assert "v3a" in body["model_version"]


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


def test_old_forecast_is_marked_stale(monkeypatch):
    monkeypatch.setattr(
        "src.api.current_date", lambda: (data_last_week() + pd.Timedelta(weeks=10)).date()
    )
    body = client.get("/forecast/colombo").json()
    assert body["stale"] is True
    assert body["warning"] is not None
    assert body["data_age_weeks"] > 6
    assert "1.7.0" in body["model_version"]


def test_fresh_forecast_is_not_stale(monkeypatch):
    monkeypatch.setattr(
        "src.api.current_date", lambda: (data_last_week() + pd.Timedelta(days=1)).date()
    )
    body = client.get("/forecast/colombo?weeks_ahead=4").json()
    assert body["stale"] is False
    assert body["warning"] is None
    assert body["data_age_weeks"] == 0


def test_ready_reports_models_and_data():
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["horizons"] == [1, 2, 4]
    assert body["areas"] == 26
    assert "fresh" in body


def test_ready_reports_provenance():
    provenance = client.get("/ready").json()["provenance"]
    assert len(provenance["code_commit"]) == 12
    assert len(provenance["dengue_rda_sha256"]) == 12
    assert "ndcu_csv_sha256" in provenance


def test_ready_returns_503_when_a_model_cannot_load(monkeypatch):
    def broken(horizon):
        raise FileNotFoundError

    monkeypatch.setattr("src.api.load_model", broken)
    assert client.get("/ready").status_code == 503


def test_60_requests_succeed_then_the_61st_is_rate_limited():
    for _ in range(RATE_LIMIT):
        assert client.get("/areas").status_code == 200
    response = client.get("/areas")
    assert response.status_code == 429
    assert "Retry-After" in response.headers
    assert "Too many requests" in response.json()["detail"]


def test_a_different_forwarded_for_ip_is_not_blocked():
    for _ in range(RATE_LIMIT):
        client.get("/areas", headers={"X-Forwarded-For": "1.1.1.1"})
    assert client.get("/areas", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 429

    assert client.get("/areas", headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200


def test_health_is_never_rate_limited():
    for _ in range(100):
        assert client.get("/health").status_code == 200


def test_the_next_minute_resets_the_count(monkeypatch):
    for _ in range(RATE_LIMIT):
        client.get("/areas")
    assert client.get("/areas").status_code == 429

    monkeypatch.setattr("src.api.now", lambda: FROZEN + 60)
    assert client.get("/areas").status_code == 200


@pytest.mark.parametrize("weeks_ahead", [1, 2, 4])
def test_forecasts_returns_26_areas_matching_forecast_exactly(weeks_ahead):
    batch = client.get(f"/forecasts?weeks_ahead={weeks_ahead}").json()
    assert len(batch["areas"]) == 26
    assert sorted(a["district"] for a in batch["areas"]) == [a["district"] for a in batch["areas"]]

    for area in batch["areas"]:
        single = client.get(f"/forecast/{area['district']}?weeks_ahead={weeks_ahead}").json()
        assert area["forecast_cases"] == single["forecast_cases"]
        assert area["cases_that_week"] == single["cases_that_week"]
        assert batch["based_on_week"] == single["based_on_week"]
        assert batch["model_version"] == single["model_version"]


def test_forecasts_unsupported_horizon_returns_422():
    assert client.get("/forecasts?weeks_ahead=3").status_code == 422


def test_forecasts_raises_500_when_areas_disagree_on_week(monkeypatch):
    def fake_forecast(district, weeks_ahead=1):
        mismatched = district == "Colombo"
        return Forecast(
            district=district,
            based_on_week="2026-01-12" if mismatched else "2026-01-05",
            cases_that_week=10,
            weeks_ahead=weeks_ahead,
            forecast_week_starting="2026-01-19" if mismatched else "2026-01-12",
            forecast_cases=5.0,
            weeks_still_being_reported=4,
            data_last_week="2026-01-12",
            data_age_weeks=1,
            stale=False,
            warning=None,
            model_version="test",
        )

    monkeypatch.setattr("src.api.forecast", fake_forecast)
    response = client.get("/forecasts?weeks_ahead=1")
    assert response.status_code == 500
    assert "disagree" in response.json()["detail"].lower()
    assert "Colombo" in response.json()["detail"]


def test_home_page_returns_html_with_the_title():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Dengue forecast map" in response.text


def test_home_page_has_the_main_structural_elements():
    response = client.get("/")
    for element_id in ("status-strip", "tile-map", "side-panel"):
        assert f'id="{element_id}"' in response.text


def test_home_page_always_says_it_is_not_official():
    """The sentence used to be part of the stale warning, so it vanished with fresh data."""
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    header = page.split("</header>")[0]
    assert "not an official Ministry of Health tool" in header


def test_shared_link_shows_a_title_a_text_and_a_picture():
    """Other apps need a full address and refuse a picture that isn't there."""
    page = client.get("/").text
    tags = dict(re.findall(r'<meta (?:property|name)="([^"]+)" content="([^"]+)">', page))
    live_url = load_config()["deploy"]["live_url"]
    assert tags["og:url"] == f"{live_url}/"
    assert tags["og:title"] in page.split("</title>")[0]
    assert tags["og:description"] == tags["description"]
    assert "not an official Ministry of Health tool" in tags["og:description"]

    assert tags["og:image"].startswith(f"{live_url}/static/")
    picture = client.get(tags["og:image"].removeprefix(live_url))
    assert picture.headers["content-type"] == "image/png"
    size = [int.from_bytes(picture.content[start : start + 4]) for start in (16, 20)]
    assert size == [int(tags["og:image:width"]), int(tags["og:image:height"])] == [1200, 630]


def test_static_index_html_is_served():
    assert client.get("/static/index.html").status_code == 200


def test_browsers_ask_for_a_new_page_after_a_release():
    """Without this header a browser can keep an old app.js for hours and mix it with the new
    page. An unchanged file still costs almost nothing: the answer is an empty 304."""
    for path in ("/", "/static/app.js", "/static/style.css"):
        response = client.get(path)
        assert response.headers["cache-control"] == "no-cache"
    etag = client.get("/static/app.js").headers["etag"]
    unchanged = client.get("/static/app.js", headers={"If-None-Match": etag})
    assert unchanged.status_code == 304
    assert unchanged.content == b""


def test_app_js_builds_the_dom_safely():
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script
    assert "eval(" not in script


def test_app_js_accuracy_note_matches_published_numbers():
    """The dashboard's accuracy line must stay traceable to the official results record."""
    with open(PROJECT_ROOT / "reports" / "horizons_summary.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    start = next(row for row in rows if row["horizon"] == "4")
    macro_mae = round(float(start["macro_model"]), 1)
    lead_pct = round(float(start["lead_vs_best_pct"]), 1)

    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert f"Average error {macro_mae} cases per area-week at +4 weeks, {lead_pct}% lower" in script


def test_dashboard_starts_with_four_weeks_and_hides_one_week():
    """The 1-week forecast is for a week that is already over when its data arrives, so the
    dashboard leaves it out. The API still serves it."""
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    buttons = re.findall(r'data-weeks-ahead="(\d)" aria-pressed="(\w+)"', page)
    assert buttons == [("2", "false"), ("4", "true")]

    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "const HORIZONS = [2, 4];" in script
    assert "const START_HORIZON = 4;" in script
    assert client.get("/forecasts?weeks_ahead=1").status_code == 200


def test_style_css_hides_elements_with_the_hidden_attribute():
    """[hidden] must win over .error-state/.dashboard's own display:flex, or an empty error
    box with Retry always shows and the dashboard shows empty while loading."""
    stylesheet = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    assert re.search(r"\[hidden\]\s*{[^}]*display:\s*none", stylesheet)


def test_home_page_is_never_rate_limited():
    for _ in range(70):
        assert client.get("/").status_code == 200


def test_forecasts_is_still_rate_limited():
    for _ in range(RATE_LIMIT):
        client.get("/forecasts")
    assert client.get("/forecasts").status_code == 429
