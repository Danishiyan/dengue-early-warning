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

## Planned approach
1. ✅ Collect weekly dengue cases per health area (see **Data** below)
2. ✅ v1.1.0: join weekly weather per area (rain, temperature, humidity) and test it against v1 (see **Does weather help?** below)
3. ✅ Explore the data (EDA) — see findings below
4. ✅ Build time-series features (lags 1–8, 4-week rolling mean, week-of-year sin/cos) with unit tests
5. ✅ Simple baselines with time-series cross-validation (see **Baselines** below)
6. ✅ Gradient boosting model, evaluated per area (see **Model results** below)
7. ✅ Serve predictions with a FastAPI web service (see **API** below)
8. ✅ Package with Docker (see **Run with Docker** below)
9. ✅ CI with GitHub Actions: Ruff lint, pytest and a Docker build on every push and PR to `main`
10. ✅ Deploy to the cloud: live on Render (see **Deployment** below); Azure Container Apps planned
11. ✅ v1.2: forecast 1, 2 and 4 weeks ahead, each with and without weather
12. ✅ v1.3: horizon-aligned baselines, macro + outbreak-week MAE, data freshness, provenance, weekly data check,
    rate limit, rollback guide (see **Baselines and outbreak weeks (v1.3)** and **Operations (v1.3)** below)
13. ⏳ v1.4: weather follow-up — longer rain/temperature/humidity lags, tested especially on outbreak weeks
14. ⏳ v1.5: prediction intervals, not just point forecasts
15. ⏳ v1.6: an alert level (e.g. low/medium/high), backtested against past outbreaks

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

## Key findings from exploration (EDA)
Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

![Weekly dengue cases in Sri Lanka](reports/figures/01_national_weekly_cases.png)

- **Outbreaks vary hugely by year:** 2017 was the worst (174,687 cases, >10,000 in one week). 2006–2008 look under-reported and the latest weeks are incomplete, so training will use 2010 onwards.
- **Two seasons a year:** cases peak in Jan–Feb and Jun–Aug, following Sri Lanka's two monsoons.
- **Areas peak at different times:** Jaffna peaks only in January (north-east monsoon); Colombo and Kandy peak in July (south-west monsoon) → the model needs area-specific features.
- **Very uneven burden:** Colombo alone has 21.9% of cases and the top 3 areas 43% → errors are evaluated per area.
- **Recent weeks are the best predictors:** autocorrelation is 0.96 at 1 week and 0.79 at 4 weeks but only 0.07 at 52 weeks → lags of 1–8 weeks as features; weather will be added to predict outbreak size.

![Seasonal pattern by area](reports/figures/04_seasonality_by_area.png)

## Baselines
Every model must beat these simple forecasts. Evaluated with **expanding-window time-series cross-validation**: train on all earlier years, test on one year (2021–2025), so the model never sees the future. Rolling-origin evaluation: each weekly forecast uses that week's observed cases, as it would in real use.

| Baseline | Rule | MAE (avg 2021–2025) |
|---|---|---|
| Same as last week | next week = this week | **11.3** |
| Mean of last 4 weeks | average of the last 4 weeks | 12.1 |
| Same week last year | value 52 weeks earlier | 27.9 |

MAE = mean absolute error in cases per area per week (lower is better). "Same as last week" is the bar the ML model has to beat.

![Baseline MAE by year](reports/figures/06_baseline_mae.png)

```bash
python -m src.baselines   # print baseline MAE, save chart + reports/baseline_results.csv
```

## Model results
**Model:** scikit-learn `HistGradientBoostingRegressor` trained with absolute-error loss on: this week's cases, lags 1–8, 4-week rolling mean, week-of-year (sin/cos) and area. Same time-series cross-validation as the baselines.

| Test year | Baseline (same as last week) | Model |
|---|---|---|
| 2021 | 7.1 | **6.9** |
| 2022 | 12.1 | **11.0** |
| 2023 | 18.0 | **17.9** (largest outbreak year, by a small margin) |
| 2024 | 10.7 | **9.1** |
| 2025 | 8.8 | **8.1** |
| **Average** | 11.34 | **10.60** (6.5% lower error) |

**Per area (2025):** the model beats the baseline in **22 of 26 areas**. It does **not** in Colombo (a tie), Gampaha, Batticaloa and Trincomalee, where it under-predicts fast-rising outbreaks (details: `reports/error_by_area_2025.csv`).

![Forecasts for Colombo, Kandy and Jaffna in 2025](reports/figures/07_forecasts_2025.png)

**What I learned:** the first model was ~15% *worse* than the baseline because this week's cases were missing from the features and the training loss (squared error) didn't match the reported metric (MAE). Fixing both made it beat the baseline. A unit test now guards the feature list.

**Limitations:** gains are modest (6.5%), and smallest in 2023, the largest outbreak year; case history alone can't anticipate sudden outbreaks in big areas. Try predicting the % change for large areas, where absolute errors are biggest. Published numbers come from the CI `results` job (Linux x86, Python 3.12). Early stopping is off, so every model uses exactly 100 trees. With early stopping on (sklearn's default above 10,000 rows) the number of trees varied between 57 and 100 per fold and amplified tiny floating-point differences between machines. A small difference remains between CPU types (e.g. an ARM Mac vs x86 Linux), about 0.07 MAE at 1 and 4 weeks. Thread count has no effect.

```bash
python -m src.evaluate   # per-area errors + forecast chart for 2025
```

## Experiment tracking
Every cross-validation result is logged to **MLflow** (an open-source tool that records each training run's settings and scores), so a future change, such as adding weather in v2, can be compared with v1 run by run instead of by memory.

- One run per method: `v1-baseline_last_week` and `v1-model`
- **Parameters:** only the settings each method really used (the baseline logs just its rule, start year and test years)
- **Metrics:** MAE for each test year (2021–2025) and the average

```bash
python -m src.experiment                                   # log both runs
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # open http://127.0.0.1:5000
```

![MLflow comparing the v1 baseline and model runs](reports/figures/09_mlflow_compare.png)

Runs are stored locally in `mlruns/` (not in Git).

## Does weather help? (v1.1.0)
Rain creates mosquito breeding sites, so weather should help. I tested it with four weekly features per area: rain in the last 4 weeks, rain in the 4 weeks before that, and mean temperature and humidity over the last 4 weeks. Every feature uses only the current week and earlier weeks (a unit test changes the last week's rain and checks that no earlier row moves).

**The rule was fixed before running the test:** use weather only if the average MAE is at least 2% lower than v1 **and** lower in at least 3 of the 5 test years.

Numbers are from the CI `results` job, canonical environment (see **Early warning** below).

| Test year | Same as last week | v1 (case history) | v2 (+ weather) |
|---|---|---|---|
| 2021 | 7.14 | **6.88** | 6.98 |
| 2022 | 12.1 | **10.96** | 11.05 |
| 2023 | 18.04 | **17.87** | 17.89 |
| 2024 | 10.67 | 9.15 | **8.98** |
| 2025 | 8.76 | 8.14 | **8.1** |
| **Average** | 11.34 | **10.6** | 10.6 |

**Result: weather did not pass at 1 week.** It lowered the average error by only 0.05% (effectively nothing, well below the 2% bar), even though it was better in 2 of 5 years, so the live API uses v1 for 1-week forecasts.

**What I learned:** for a forecast **one week ahead**, this week's cases already carry most of the signal (autocorrelation 0.96), so weather adds nothing measurable. Rain matters most while an outbreak is building, which takes weeks. **Done in v1.2:** forecast 1, 2 and 4 weeks ahead and measure whether weather adds more as the warning time grows, again with the rule written first.

```bash
python -m src.experiment   # v1 vs v2 for every horizon, same CV -> MLflow runs + reports/horizons_summary.csv, horizons_by_year.csv
```

## Early warning: 1, 2 and 4 weeks ahead (v1.2)
Health teams need time to act, so v1.2 forecasts 1, 2 and 4 weeks ahead, one model per horizon.
The decision rules were written in [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) before any results: use weather (v2) only if
average MAE is at least 2% lower than without it (v1) AND better in at least 3 of 5 test years.

| Weeks ahead | Baseline (current-week persistence) | v1 (case history) | v2 (+ weather) | Weather gain | Years better | Served |
|---|---|---|---|---|---|---|
| 1 | 11.34 | 10.60 | 10.60 | 0.05% | 2 of 5 | v1 |
| 2 | 13.03 | 12.25 | 12.07 | 1.47% | 4 of 5 | v1 |
| 4 | 17.07 | 15.35 | 15.00 | 2.30% | 2 of 5 | v1 |

Numbers are from the CI `results` job: a canonical Linux environment, same thread settings as the production
image (`reports/environment.txt`), with early stopping off so every model uses exactly 100 trees. The rule needs
**both** conditions: at 4 weeks the 2.30% gain alone would pass, but only 2 of 5 years do, so v1 is still served.

![MAE by forecast horizon](reports/figures/11_mae_by_horizon.png)

> **Correction (v1.2.1 → v1.2.2):** v1.2.1 found and fixed two cross-validation issues — a leak, then a label-week
> and rounding assumption — and, on a Mac, that left weather passing the rule at 4 weeks by a narrow margin (3 of
> 5 years, 2.56% gain), flagged there as fragile. Our diagnosis: with early stopping on, the number of trees per
> fold varied from 57 to 100 at 1 week; changing the thread count on a Mac changed nothing. The varying tree count
> was amplifying tiny floating-point differences between machines enough to flip that close decision. v1.2.2
> switches to fixed-size training (100 trees, early stopping off) and publishes from CI's canonical Linux
> environment. There, weather manages only 2 of 5 years at 4 weeks (2.30% gain) — not close to the rule at any
> horizon. The rule itself (≥ 2% gain **and** ≥ 3 of 5 years) was never changed. This removes the variable
> stopping point; small differences between CPU types remain. Whether 100 trees is the best size has not been
> tested yet.

- The model's lead over the baseline is 6.5% / 6.0% / 10.1% at 1 / 2 / 4 weeks — largest at 4 weeks.
- Weather did not meet the pre-registered rule, so it is not used. This experiment (one model per setting, five
  yearly test folds) does not establish whether the small effect is real. At 4 weeks, with fixed-size training,
  the gain is 2.30% in 2 of 5 years, not 3 — a very small margin away from the rule, not a large one.
- Try it: `/forecast/Colombo?weeks_ahead=4` (allowed values 1, 2, 4; anything else returns 422).

## Baselines and outbreak weeks (v1.3)
Pre-registered before results: [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md). Full detail: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

**Every horizon now has three naive baselines, not one:** persistence (current-week cases), rolling level
(mean of the last 4 weeks) and seasonal naive (the same week 52 weeks ago). Numbers from the CI `results` job.

| Weeks ahead | Persistence | Rolling level | Seasonal naive | Model |
|---|---|---|---|---|
| 1 | 11.34 | 12.10 | 27.92 | 10.60 |
| 2 | 13.03 | 14.08 | 27.67 | 12.25 |
| 4 | 17.07 | 17.65 | 27.19 | 15.35 |

Persistence is the strongest naive baseline at every horizon; the model beats it by 6.5% / 6.0% / 10.1%.

**Outbreak weeks:** an area-week whose target is above that area's own 90th-percentile weekly cases, using only
that fold's training years. 568 / 573 / 589 such weeks across 2021–2025, at 1 / 2 / 4 weeks.

| Weeks ahead | Model MAE | Persistence MAE | Model's lead |
|---|---|---|---|
| 1 | 27.02 | 27.62 | +2.2% |
| 2 | 33.90 | 32.37 | −4.7% |
| 4 | 44.03 | 44.63 | +1.4% |

In outbreak weeks the model is about as good as persistence: +2.2% at 1 week, −4.7% at 2 weeks, +1.4% at 4 weeks.
Its overall lead comes from ordinary weeks. This is the main limitation for early warning, and the reason for
the planned prediction intervals, alert backtest and weather follow-up.

(Macro-MAE — average of per-area MAE, each area counted once — equals the plain pooled MAE here, because every
area has the same number of weeks in each test year.)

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
