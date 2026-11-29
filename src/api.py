"""Web API that serves dengue forecasts 1, 2 or 4 weeks ahead."""

import logging
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.features import FEATURES_CSV, HORIZONS, RECENT_WEEKS
from src.train import FEATURE_SETS, SERVE, model_path

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sri Lanka Dengue Early Warning",
    description=(
        "Forecasts dengue cases for 26 Sri Lankan health areas, 1, 2 or 4 weeks after "
        "the latest fully reported week."
    ),
    version="1.2.2",
)


class Forecast(BaseModel):
    district: str
    based_on_week: str
    cases_that_week: int
    weeks_ahead: int
    forecast_week_starting: str
    forecast_cases: float
    weeks_still_being_reported: int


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
        weeks_still_being_reported=RECENT_WEEKS,
    )
