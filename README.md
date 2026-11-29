# dengue-early-warning

[![CI](https://github.com/Danishiyan/dengue-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/Danishiyan/dengue-early-warning/actions/workflows/ci.yml)

Forecasting dengue cases 1, 2 and 4 weeks ahead for 26 Sri Lankan health areas from Ministry of Health weekly case data.

**🌐 Live demo:** [dengue-early-warning-lwgf.onrender.com/docs](https://dengue-early-warning-lwgf.onrender.com/docs) — try `GET /forecast/{area}?weeks_ahead=` in the browser (first request after a quiet period can take ~50 s while the free server wakes up). Data currently ends in the week of 2026-08-10, so the live forecasts are for past weeks — see **Model results** below.

Example: `GET /forecast/colombo`
```json
{
  "district": "Colombo",
  "based_on_week": "2026-08-10",
  "cases_that_week": 584,
  "weeks_ahead": 1,
  "forecast_week_starting": "2026-08-17",
  "forecast_cases": 495.6,
  "weeks_still_being_reported": 4,
  "data_last_week": "2026-09-07",
  "data_age_weeks": 11,
  "stale": true,
  "warning": "Stale forecast: the newest data is from 2026-09-07 (11 weeks old); the forecast week has already passed.",
  "model_version": "1.3.0 (v1 features)"
}
```
`stale: true` — the source data currently ends in Sep 2026, so this forecast's own target week has already
passed; see **Operations (v1.3)** below.

**Results (v1.2.2):** average MAE 2021–2025, cases per area per week (lower is better). Published numbers come
from one canonical environment (the CI `results` job), chosen to match production. The data is still downloaded
live, so results can change when the source data changes. See `reports/environment.txt`.

| Weeks ahead | Baseline | Model | Lead over baseline | Features |
|---|---|---|---|---|
| 1 | 11.34 | 10.60 | 6.5% | case history |
| 2 | 13.03 | 12.25 | 6.0% | case history |
| 4 | 17.07 | 15.35 | 10.1% | case history |

> Project 2 of my AI/ML portfolio · v1.2 deployed on Render · Azure deployment planned.

![Live demo: calling the forecast API on Render](reports/figures/10_live_demo.gif)

## Architecture

```mermaid
flowchart TD
    A["MoH weekly data (.rda)"] -->|download_data.py| B[("dengue_weekly.csv")]
    B -->|features.py| C[("features.csv")]
    C -->|baselines.py| D["Baselines: MAE 11.34"]
    C -->|train.py| E["Gradient boosting: MAE 10.60"]
    E -->|joblib| F[("model_h1.joblib, model_h2.joblib, model_h4.joblib")]
    F --> G["FastAPI service"]
    G --> H["Docker image"]
    H -->|auto-deploy from main| R["Render (live)"]
    H -.->|planned| I["Azure Container Apps"]
    J["GitHub Actions CI: lint, test, build"] -.-> H
```

Solid arrows show data flow (labelled with the script that runs each step); dashed arrows are planned work or checks.

## Problem
Dengue is one of Sri Lanka's biggest public-health problems. Outbreaks follow rain and
temperature with a delay of a few weeks. This project predicts **next week's dengue cases
per health area** so that health teams could act early.

Goals, users, scope, non-goals and risks are in the [product requirements](docs/PRD.md); what the model is for, how it was tested and where it is weaker are in the [model card](docs/MODEL_CARD.md); decision rules fixed before an experiment runs are in [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).

## Run it yourself
Core steps (the CI `results` job also runs baselines, evaluate and experiment, and writes reports/environment.txt):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m src.download_data && python -m src.download_weather && python -m src.features
python -m src.train
python -m pytest -v
```

## Data
| | |
|---|---|
| **Source** | Weekly Epidemiological Reports, Epidemiology Unit, Ministry of Health, Sri Lanka — in tidy form via the [denguedatahub](https://github.com/thiyangt/denguedatahub) R package by Thiyanga Talagala (GPL-3) |
| **Coverage** | Week 52 of 2006 → week 37 of 2026 (weekly) |
| **Areas** | 26 health areas: the 25 districts + Kalmunai (a separate regional health area) |
| **Size** | 26,753 rows · columns `year, week, start_date, end_date, district, cases` |
| **Quality checks** | 0 missing values · 0 duplicate (year, week, area) rows · two date formats in the source, unified while loading |

**Weather (v1.1.0 experiment):** daily rain, mean temperature and mean humidity for each area's main town from the [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (weather data by Open-Meteo.com, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), October 2009 to two days ago, turned into weekly features. Each point was checked to lie inside Sri Lanka (the place-name lookup first put Matara in Indonesia).

The data is **not stored in this repo**. `python -m src.download_data` (see **Run it yourself** above) downloads it:
`data/raw/srilanka_weekly_data.rda` (original) → `data/raw/dengue_weekly.csv` (tidy CSV). `python -m src.download_weather`
adds `data/external/weather_daily.csv` (26 areas x daily weather).

## Operations (v1.3)
- **Stale forecasts:** a forecast is never withheld — it's always returned, with `stale: true` and a `warning`
  if its target week has already passed, or if the input data is more than `freshness.max_data_age_weeks`
  (6) weeks old. See the example at the top of this README.
- **`/health` vs `/ready`:** `/health` only says the process is up (used by Render's health check and the CI
  smoke test). `/ready` actually loads every served model and the data, and returns 503 if either fails.
- **Provenance:** `/ready` reports what produced the running models — data checksums (`dengue_rda_sha256`,
  `weather_csv_sha256`), the git commit they were trained from, and the training environment (Python, platform,
  scikit-learn version). Recorded at training time in `models/provenance.json` and `reports/provenance.json`.
- **Weekly data check:** `.github/workflows/data-check.yml` re-downloads the source data every Monday and
  validates it (columns, dates, non-negative integer cases, no duplicates, 26 areas, no reporting gap over 9
  days). Fails CI on malformed data; opens or updates a "Data source is late" GitHub issue if the newest week is
  too old.
- **Rate limit:** 60 requests per minute per client IP (`rate_limit.per_minute`); over the limit returns 429.
  `/health` and `/ready` are never limited.
- **Rollback:** see [docs/ROLLBACK.md](docs/ROLLBACK.md).

## API
A FastAPI service returns a forecast for any of the 26 areas, 1, 2 or 4 weeks ahead.

```bash
uvicorn src.api:app --reload        # start the API (needs models/ from python -m src.train)
```
Then open **http://127.0.0.1:8000/docs** for interactive documentation.

![Interactive API docs with a live forecast for Colombo](reports/figures/08_api_docs.png)

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status": "ok"}` (used by the cloud and the CI smoke test to check the app is alive) |
| `GET /ready` | Every model and the data load successfully, plus provenance (see **Operations (v1.3)** below); 503 if not |
| `GET /areas` | The 26 area names |
| `GET /forecast/{area}?weeks_ahead=` | The latest fully reported week (under the four-week reporting-delay rule) and the forecast that many weeks later (1, 2 or 4; default 1; anything else returns 422) |

Example: `GET /forecast/colombo?weeks_ahead=1`
```json
{
  "district": "Colombo",
  "based_on_week": "2026-08-10",
  "cases_that_week": 584,
  "weeks_ahead": 1,
  "forecast_week_starting": "2026-08-17",
  "forecast_cases": 495.6,
  "weeks_still_being_reported": 4,
  "data_last_week": "2026-09-07",
  "data_age_weeks": 11,
  "stale": true,
  "warning": "Stale forecast: the newest data is from 2026-09-07 (11 weeks old); the forecast week has already passed.",
  "model_version": "1.3.0 (v1 features)"
}
```
The newest 4 weeks are still being reported, so their counts are too low (found in the EDA). The API forecasts from the latest **complete** week instead, so a partly reported week never looks like a sudden drop or outbreak. Before this change, the same request used the partly reported week of 7 Sep (11 cases) and forecast 50.5, far below the real level.

## Run with Docker
The image runs the whole pipeline at build time (download data → build features → train model),
so it starts with fresh data and a trained model inside. Nothing needs to be installed except Docker.

```bash
docker build -t dengue-api .                       # ~4 min first time (downloads packages + data, trains)
docker run --rm -p 8000:8000 dengue-api            # start the API
curl http://localhost:8000/health                  # {"status":"ok"}
curl http://localhost:8000/forecast/colombo
```
Then open **http://localhost:8000/docs**. Stop with `Ctrl+C`.

- Base image `python:3.12-slim`, runtime packages only (`requirements.txt`), runs as a non-root user.
- Image size: ~865 MB (mostly pandas, scikit-learn, scipy and matplotlib).
- Rebuilding the image re-downloads the data and retrains the model, which makes it the way to refresh forecasts.
- CPU threads are limited to 1 (`OMP_NUM_THREADS`, `LOKY_MAX_CPU_COUNT`) so training doesn't stall on small cloud CPUs (see **Deployment**).

## Deployment
The same Docker image is deployed to **Render** (free web service, Singapore region):

| | |
|---|---|
| **Live URL** | https://dengue-early-warning-lwgf.onrender.com/docs |
| **Deploys** | Automatically on every merge to `main` (after CI passes on the PR) |
| **Health check** | Render calls `GET /health` and only switches traffic to a new version that answers it |
| **Port** | Read from the `PORT` variable the platform sets (8000 locally) |
| **Free-tier limits** | 0.1 CPU, 512 MB RAM; sleeps after inactivity, so the first request can take ~50 s |

See [docs/ROLLBACK.md](docs/ROLLBACK.md) for how to roll back a bad deploy.

**Deployment bug I fixed:** the first cloud build froze for 16 minutes while training, although the same Dockerfile trains in seconds in CI. Small cloud containers report the host machine's CPU count, not their own small share, so scikit-learn's OpenMP started many threads that fought over a fraction of one CPU. Setting `OMP_NUM_THREADS=1` and `LOKY_MAX_CPU_COUNT=1` in the Dockerfile fixed it: the build now takes about 1.5 minutes.

**Next:** deploy the same image to Azure Container Apps (no code changes needed, since the port comes from `PORT`).

**Data check:** a weekly scheduled workflow (`.github/workflows/data-check.yml`, Mondays 02:17 UTC) re-downloads the
raw data to a temp folder, validates it (columns, dates, non-negative integer cases, no duplicates, 26 areas, no
reporting gap over 9 days) and fails CI if anything is wrong; if the newest week is older than
`freshness.max_data_age_weeks`, it opens or updates a "Data source is late" GitHub issue instead. Scheduled workflows
only run from the default branch, so this starts running once this PR is merged to `main`.

## Project structure
```
data/
  raw/          # original downloaded data (not in Git)
  external/     # extra sources, e.g. weather (not in Git)
  processed/    # cleaned, joined data (not in Git)
notebooks/      # exploration
src/            # project code
tests/          # automated tests
configs/        # settings (config.yaml: paths, data, evaluation, model, logging)
docs/           # product requirements (PRD), model card and experiment plans
models/         # trained models (not in Git)
mlruns/         # MLflow experiment runs (not in Git)
reports/figures # charts
```

## Licence
MIT
