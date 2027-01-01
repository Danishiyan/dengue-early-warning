"""Web API that serves dengue forecasts 1, 2 or 4 weeks ahead."""

import json
import logging
import time
from datetime import date
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import PROJECT_ROOT, load_config
from src.features import FEATURES_CSV, HORIZONS
from src.train import FEATURE_SETS, MODELS_DIR, SERVE, model_path

STATIC_DIR = PROJECT_ROOT / "static"

logger = logging.getLogger(__name__)

FRESHNESS = load_config()["freshness"]
APP_VERSION = "1.7.0"

app = FastAPI(
    title="Sri Lanka Dengue Early Warning",
    description=(
        "Forecasts dengue cases for 26 Sri Lankan health areas, 1, 2 or 4 weeks after "
        "the latest fully reported week."
    ),
    version=APP_VERSION,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

RATE_LIMIT = load_config()["rate_limit"]["per_minute"]
UNLIMITED_PATHS = {"/health", "/ready", "/"}
UNLIMITED_PREFIXES = ("/static/",)  # page assets, like the unlimited paths above
# Per-process memory: fine for one instance; several instances would need a shared
# store (e.g. Redis) instead.
REQUEST_COUNTS: dict[str, tuple[int, int]] = {}


def now() -> float:
    """Current time in seconds since the epoch. A function, so tests can pretend it is any time."""
    return time.time()


def reset_rate_limit() -> None:
    """Clear the in-memory limiter state (used by tests so they don't affect each other)."""
    REQUEST_COUNTS.clear()


def client_ip(request: Request) -> str:
    """The caller's IP: the first X-Forwarded-For value if present, else the socket address."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    """Fixed window, one minute, per client IP.

    /health, /ready, / and /static/* (page assets) are never limited; the API calls
    themselves (/areas, /forecast, /forecasts) stay limited.
    """
    path = request.url.path
    if path in UNLIMITED_PATHS or path.startswith(UNLIMITED_PREFIXES):
        return await call_next(request)

    window = int(now() // 60)
    for stale_ip in [ip for ip, (win, _) in REQUEST_COUNTS.items() if win != window]:
        del REQUEST_COUNTS[stale_ip]  # drop entries from older windows so the dict stays small

    ip = client_ip(request)
    _, count = REQUEST_COUNTS.get(ip, (window, 0))
    count += 1
    REQUEST_COUNTS[ip] = (window, count)

    if count > RATE_LIMIT:
        retry_after = 60 - int(now() % 60)
        return JSONResponse(
            status_code=429,
            content={"detail": f"Too many requests, try again in {retry_after} s"},
            headers={"Retry-After": str(retry_after)},
        )
    return await call_next(request)


@app.middleware("http")
async def check_for_new_page(request: Request, call_next):
    """Browsers may store the page and its files, but must ask if they changed before using them.

    Without this, a browser guesses how long to keep them and can mix an old app.js with a
    new index.html after a release.
    """
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


class Forecast(BaseModel):
    district: str
    based_on_week: str
    cases_that_week: int
    weeks_ahead: int
    forecast_week_starting: str
    forecast_cases: float
    weeks_still_being_reported: int
    data_last_week: str
    data_age_weeks: int
    stale: bool
    warning: str | None
    model_version: str


class AreaForecast(BaseModel):
    district: str
    cases_that_week: int
    forecast_cases: float


class ForecastsResponse(BaseModel):
    weeks_ahead: int
    based_on_week: str
    forecast_week_starting: str
    data_last_week: str
    data_age_weeks: int
    stale: bool
    warning: str | None
    model_version: str
    areas: list[AreaForecast]


@lru_cache
def load_model(horizon: int):
    return joblib.load(model_path(horizon))


@lru_cache
def load_latest_rows() -> pd.DataFrame:
    """The latest fully reported week for every area, with all feature columns.

    The newest weeks are still being reported (`is_recent`), so their counts are too low.
    Forecasting from them would look like a sudden drop or rise, so they are skipped.
    """
    week_cols = [f"target_h{h}_week" for h in HORIZONS]
    df = pd.read_csv(FEATURES_CSV, parse_dates=["start_date", *week_cols])
    df["district"] = df["district"].astype("category")
    df = df.sort_values(["district", "start_date"])
    complete = df[~df["is_recent"]]
    return complete.groupby("district", observed=True).tail(1)


def forecast_week(row: pd.Series, horizon: int) -> pd.Timestamp:
    """The real date of the forecast week, or +horizon weeks if the label week doesn't exist yet."""
    label_week = row[f"target_h{horizon}_week"]
    if pd.notna(label_week):
        return label_week
    return row["start_date"] + pd.Timedelta(weeks=horizon)


def current_date() -> date:
    """Today's date. A function, so tests can pretend it is any day."""
    return date.today()


@lru_cache
def data_last_week() -> pd.Timestamp:
    """Newest reporting week in the data, including weeks still being reported."""
    weeks = pd.read_csv(FEATURES_CSV, usecols=["start_date"], parse_dates=["start_date"])
    return weeks["start_date"].max()


@lru_cache
def weeks_still_being_reported() -> int:
    """How many of the newest weeks are skipped, because their counts are not complete yet."""
    df = pd.read_csv(FEATURES_CSV, usecols=["start_date", "is_recent"])
    return int(df.loc[df["is_recent"], "start_date"].nunique())


def data_age_weeks() -> int:
    """Whole weeks between the newest data week and today."""
    return (pd.Timestamp(current_date()) - data_last_week()).days // 7


def freshness(target_week: pd.Timestamp) -> dict:
    """Is this forecast still useful? Stale if its week has already ended or the data is too old."""
    today = pd.Timestamp(current_date())
    age = data_age_weeks()
    week_passed = target_week + pd.Timedelta(days=7) <= today
    stale = week_passed or age > FRESHNESS["max_data_age_weeks"]
    warning = None
    if stale:
        warning = (
            f"Stale forecast: the newest data is from {data_last_week().date()} ({age} weeks old)"
        )
        warning += "; the forecast week has already passed." if week_passed else "."
    return {
        "data_last_week": data_last_week().date().isoformat(),
        "data_age_weeks": age,
        "stale": stale,
        "warning": warning,
    }


@lru_cache
def load_provenance() -> dict:
    """What data, code and environment produced the served models, if recorded."""
    path = MODELS_DIR / "provenance.json"
    if not path.exists():
        logger.warning("No provenance.json found at %s", path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/", response_class=FileResponse)
def home() -> FileResponse:
    """Serve the dashboard home page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/areas")
def areas() -> list[str]:
    return sorted(load_latest_rows()["district"].astype(str))


@app.get("/forecast/{district}", response_model=Forecast)
def forecast(
    district: str,
    weeks_ahead: int = Query(1, description="How many weeks ahead to forecast: 1, 2 or 4"),
) -> Forecast:
    if weeks_ahead not in SERVE:
        raise HTTPException(status_code=422, detail=f"weeks_ahead must be one of {sorted(SERVE)}")

    rows = load_latest_rows()
    row = rows[rows["district"].astype(str).str.lower() == district.lower()]
    if row.empty:
        logger.warning("Forecast requested for unknown area: %s", district)
        raise HTTPException(status_code=404, detail=f"Unknown area: {district}")

    features = FEATURE_SETS[SERVE[weeks_ahead]]
    prediction = float(load_model(weeks_ahead).predict(row[features])[0])
    latest = row.iloc[0]
    target_week = forecast_week(latest, weeks_ahead)
    return Forecast(
        district=str(latest["district"]),
        based_on_week=latest["start_date"].date().isoformat(),
        cases_that_week=int(latest["cases"]),
        weeks_ahead=weeks_ahead,
        forecast_week_starting=target_week.date().isoformat(),
        forecast_cases=round(max(prediction, 0.0), 1),
        weeks_still_being_reported=weeks_still_being_reported(),
        **freshness(target_week),
        model_version=f"{APP_VERSION} ({SERVE[weeks_ahead]} features)",
    )


@app.get("/forecasts", response_model=ForecastsResponse)
def forecasts(
    weeks_ahead: int = Query(1, description="How many weeks ahead to forecast: 1, 2 or 4"),
) -> ForecastsResponse:
    """All 26 areas in one call, sorted by name. Calls forecast() per area, so the numbers
    are identical to /forecast/{area} for the same horizon (same model, features, clipping,
    freshness logic)."""
    if weeks_ahead not in SERVE:
        raise HTTPException(status_code=422, detail=f"weeks_ahead must be one of {sorted(SERVE)}")

    districts = sorted(load_latest_rows()["district"].astype(str))
    per_area = [forecast(district, weeks_ahead) for district in districts]
    first = per_area[0]
    for area in per_area:
        if (
            area.based_on_week != first.based_on_week
            or area.forecast_week_starting != first.forecast_week_starting
        ):
            logger.error(
                "Areas disagree on forecast week for weeks_ahead=%s: %s is based on %s "
                "(forecast week %s) but %s is based on %s (forecast week %s)",
                weeks_ahead,
                first.district,
                first.based_on_week,
                first.forecast_week_starting,
                area.district,
                area.based_on_week,
                area.forecast_week_starting,
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Areas disagree on forecast week: {first.district} is based on "
                    f"{first.based_on_week} (forecast week {first.forecast_week_starting}) but "
                    f"{area.district} is based on {area.based_on_week} "
                    f"(forecast week {area.forecast_week_starting})"
                ),
            )

    return ForecastsResponse(
        weeks_ahead=first.weeks_ahead,
        based_on_week=first.based_on_week,
        forecast_week_starting=first.forecast_week_starting,
        data_last_week=first.data_last_week,
        data_age_weeks=first.data_age_weeks,
        stale=first.stale,
        warning=first.warning,
        model_version=first.model_version,
        areas=[
            AreaForecast(
                district=f.district,
                cases_that_week=f.cases_that_week,
                forecast_cases=f.forecast_cases,
            )
            for f in per_area
        ],
    )


@app.get("/ready")
def ready() -> dict:
    """Readiness: every served model and the data load. /health only says the process is up."""
    try:
        for horizon in SERVE:
            load_model(horizon)
        rows = load_latest_rows()
    except Exception as err:
        logger.exception("Not ready: a model or the data could not be loaded")
        raise HTTPException(status_code=503, detail="Models or data not available") from err
    age = data_age_weeks()
    prov = load_provenance()
    provenance = {
        "trained_at": prov.get("trained_at"),
        "code_commit": (prov.get("code_commit") or "")[:12],
        "dengue_rda_sha256": (prov.get("data", {}).get("dengue_rda_sha256") or "")[:12],
        "ndcu_csv_sha256": (prov.get("data", {}).get("ndcu_csv_sha256") or "")[:12],
        "weather_csv_sha256": (prov.get("data", {}).get("weather_csv_sha256") or "")[:12],
        "weather_end": prov.get("data", {}).get("weather_end"),
        "platform": prov.get("environment", {}).get("platform"),
    }
    return {
        "status": "ready",
        "horizons": sorted(SERVE),
        "areas": len(rows),
        "data_last_week": data_last_week().date().isoformat(),
        "data_age_weeks": age,
        "fresh": age <= FRESHNESS["max_data_age_weeks"],
        "provenance": provenance,
    }
