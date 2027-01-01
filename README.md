# Dengue case forecasting for Sri Lanka (research demo)

[![CI](https://github.com/Danishiyan/dengue-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/Danishiyan/dengue-early-warning/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Danishiyan/dengue-early-warning)](https://github.com/Danishiyan/dengue-early-warning/releases/latest)
[![Licence](https://img.shields.io/github/license/Danishiyan/dengue-early-warning)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)

Forecasts weekly dengue cases 1, 2 and 4 weeks ahead for Sri Lanka's 26 health areas from
Ministry of Health case data, and serves them through a live API and dashboard. This is a
research demo, not an early-warning system: public case data arrives a median of 75 days late,
and the alert backtest found no timely alerts. It is not an official Ministry of Health tool.
The repo keeps its original name so existing links still work.

## Why it matters
Dengue is one of Sri Lanka's biggest public-health problems. Outbreaks follow rain and
temperature with a delay of a few weeks, so forecasts could give health teams time to act,
but only if case data arrived much faster. This project measures how far today's public data
allows that, and where the model beats a simple "repeat last week" forecast.

**🌐 Live demo:** [dengue-early-warning-lwgf.onrender.com](https://dengue-early-warning-lwgf.onrender.com/) —
API docs: [/docs](https://dengue-early-warning-lwgf.onrender.com/docs) (first request after a quiet period can
take ~50 s while the free server wakes up).

![Live dashboard: dengue forecast map for 26 Sri Lankan health areas](reports/figures/12_dashboard_desktop.png)

*Live data, 4 Dec 2026 (v1.7.0) — source data ends 7 Sep 2026, so forecasts are marked stale.*

## What it does
**Timing limitation:** this was measured with denguedatahub only, where the API skips four recent reporting weeks. Under an origin-plus-four-weeks
issue-date proxy, validation gives median effective lead times of −21, −14 and 0 days for the
1-, 2- and 4-week horizons. These nominal horizons are measured from the input week, not today's
date. This is a research demo; operational early-warning alerts are not validated.
[Timing and alert backtest](docs/ALERT_VALIDATION.md).

- Shows a live dashboard: a tile map of all 26 areas that opens with the 4-week forecast and can switch to 2 weeks, a data-freshness strip and a stale-data warning.
- Forecasts dengue cases 1, 2 and 4 weeks ahead for each of Sri Lanka's 26 health areas, from the Ministry of Health's weekly case reports and, since June 2026, the National Dengue Control Unit's weekly PDF reports.
- Serves predictions through a FastAPI service that flags stale forecasts, reports model provenance, and rate-limits callers.
- Keeps itself up to date: every deploy fetches the latest case data and retrains when the data or the code changed, and a scheduled check collects new dengue reports and weather twice a week, checks them and triggers the redeploy.

## Results
Average MAE 2021–2025, cases per area per week (lower is better). Published numbers come from one canonical
CI environment, chosen to match production (see **Engineering highlights** below).

| Weeks ahead | Model MAE | Persistence baseline MAE | Model's lead |
|---|---|---|---|
| 1 | 10.60 | 11.34 | 6.5% |
| 2 | 12.25 | 13.03 | 6.0% |
| 4 | 15.00 | 17.07 | 12.1% |

Since v1.5 (released 3 Dec 2026) the 4-week forecast uses weather, after a pre-registered test showed 2.28%
lower MAE than v1 on 2021–2025, better in 4 of 5 years. The test years were used in earlier experiments, so
this is not an independent holdout result. 1 and 2 weeks stay case-history only. See the [model card](docs/MODEL_CARD.md).

Better than the baseline in 22 of 26 areas in 2025.

On outbreak weeks, the served configurations have 2.2% / −4.7% / 11.0% lower MAE than persistence at
1 / 2 / 4 weeks respectively: the 2-week model is worse than persistence. See the
[model card](docs/MODEL_CARD.md#limitations-and-next-steps) for limitations and next steps.

## Architecture

```mermaid
flowchart TD
    A["MoH weekly data (.rda)"] -->|download_data.py| B[("dengue_weekly.csv")]
    P["Weekly NDCU reports (PDF, via ReliefWeb)"] -->|ndcu_update.py: sums checked| N[("ndcu_weekly.csv, GitHub release")]
    N -->|combine_data.py| B
    B -->|features.py| C[("features.csv")]
    W["Open-Meteo weather archive"] -->|weather_update.py| X[("weather_daily.csv, GitHub release")]
    X -->|features.py: weather blocks for 4-week model| C
    C -->|baselines.py| D["Baselines: MAE 11.34"]
    C -->|train.py| E["Gradient boosting: one model per horizon"]
    E -->|joblib| F[("model_h1.joblib, model_h2.joblib, model_h4.joblib")]
    F --> G["FastAPI service"]
    G --> H["Docker image"]
    H -->|auto-deploy from main| R["Render (live)"]
    K["Data check, twice a week (GitHub Actions)"] -->|deploy hook when there is new dengue data| R
    K -->|new reports and weather, only if every check passed| N
    K --> X
    J["GitHub Actions CI: lint, test, build"] -.-> H
```

Solid arrows show data flow (labelled with the script that runs each step); dashed arrows are checks.

## Engineering highlights
- Found and fixed a cross-validation leak that let late-year rows train on labels inside the test year — [write-up](docs/MODEL_CARD.md#correction-v121).
- Fixed a cloud build that froze for 16 minutes (OpenMP thread oversubscription in a small container) — now ~1.5 minutes — [story](docs/DEPLOYMENT.md).
- Decision rules (adopt weather? which baseline wins?) are written down before each experiment runs, and later corrections are labelled as corrections — [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).
- Published numbers come from one canonical CI environment, not whichever machine happened to train the model — [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- Every forecast carries a staleness flag; training records data/code/environment provenance exposed by `/ready`. A scheduled job collects new reports and weather, checks their quality and freshness and, when there is a new dengue week, triggers an automatic retrain and redeploy — [details](docs/DEPLOYMENT.md).
- Automated tests, CI on pull requests to `main` and pushes to `main`, a Docker container smoke test, a per-IP rate limit and a written rollback procedure — [docs/ROLLBACK.md](docs/ROLLBACK.md). Run `python -m pytest -q` for the current test count.

## Quick start
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.download_data && python -m src.combine_data      # history + weekly reports
python -m src.weather_update --published                       # current weather table
python -m src.features && python -m src.train
python -m pytest -v

uvicorn src.api:app --reload        # http://127.0.0.1:8000/docs
```

### Docker
```bash
docker build -t dengue-api .                       # ~4 min first time (downloads packages + data, trains)
docker run --rm -p 8000:8000 dengue-api            # start the API
curl http://localhost:8000/health                  # {"status":"ok"}
curl http://localhost:8000/forecast/colombo
```

### API example
![Live demo: calling the forecast API on Render](reports/figures/10_live_demo.gif)

| Endpoint | Returns |
|---|---|
| `GET /` | The dashboard page (static HTML/JS served by the same FastAPI app) |
| `GET /forecasts?weeks_ahead=` | All 26 areas in one call (1, 2 or 4). Shared fields (based_on_week, forecast_week_starting, data age, stale, warning, model_version) appear once at the top; each area has district, cases_that_week and forecast_cases. |
| `GET /health` | `{"status": "ok"}` (used by the cloud and the CI smoke test to check the app is alive) |
| `GET /ready` | Every model and the data load successfully, plus provenance (see the [model card](docs/MODEL_CARD.md#operations-v13)); 503 if not |
| `GET /areas` | The 26 area names |
| `GET /forecast/{area}?weeks_ahead=` | The latest complete week and the forecast that many weeks later (1, 2 or 4; default 1; anything else returns 422) |

`GET /forecast/colombo?weeks_ahead=4` on 1 January 2027
```json
{
  "district": "Colombo",
  "based_on_week": "2026-12-14",
  "cases_that_week": 715,
  "weeks_ahead": 4,
  "forecast_week_starting": "2027-01-11",
  "forecast_cases": 579.1,
  "weeks_still_being_reported": 0,
  "data_last_week": "2026-12-14",
  "data_age_weeks": 2,
  "stale": false,
  "warning": null,
  "model_version": "1.7.0 (v3a features)"
}
```

## Data and licence
- Dengue cases: Weekly Epidemiological Reports, Ministry of Health, Sri Lanka, via the [denguedatahub](https://github.com/thiyangt/denguedatahub) R package (GPL-3).
- Since 8 June 2026: Weekly Dengue Update, National Dengue Control Unit, Ministry of Health, Sri Lanka, downloaded from [ReliefWeb](https://reliefweb.int).
- Weather: [Open-Meteo](https://open-meteo.com) historical archive, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Project structure
```
src/      # project code
tests/    # automated tests
configs/  # settings (config.yaml)
docs/     # PRD, model card, experiment plan and history
reports/  # charts and published results (CI-generated)
```

## Docs
- [Experiments and results history](docs/EXPERIMENTS.md)
- [Model card](docs/MODEL_CARD.md)
- [Data](docs/DATA.md)
- [Product requirements](docs/PRD.md)
- [Experiment plan](docs/EXPERIMENT_PLAN.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Rollback guide](docs/ROLLBACK.md)
- [Data source audit](docs/DATA_AUDIT.md)
- [Changelog](CHANGELOG.md)

## Roadmap
- v1.5: weather follow-up release (4-week weather blocks passed the adoption rule) — released 3 Dec 2026
- Prediction intervals (research, in v1.6.0) — initial raw/static/rolling experiments reproduced on Linux; all horizons fail the predefined rolling screen, so intervals remain unadopted. [Plan](docs/INTERVAL_PLAN.md) · [local diagnostics](docs/INTERVAL_VALIDATION.md) · [Linux reference results](docs/INTERVAL_LINUX.md). API still returns point forecasts only.
- Alert levels (research, in v1.6.0): relative low/medium/high levels backtested locally; reporting-delay timing prevents early-warning adoption. [Plan](docs/ALERT_PLAN.md) · [diagnostics](docs/ALERT_VALIDATION.md).
- Data source audit (research, in v1.6.0): releases arrive 41–427 days after their newest week (median 75) and the newest weeks are rarely corrected, so operational early warning needs a faster data source. [Audit](docs/DATA_AUDIT.md).
- v1.7: auto-refresh — builds use a pinned, checksum-verified weather snapshot, and the weekly data check retrains and redeploys the live service when the source publishes new data — released 4 Dec 2026. [Details](docs/DEPLOYMENT.md)

## Licence
[MIT](LICENSE)
