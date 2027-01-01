# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]
### Added
- The data check can be run by hand with `force_redeploy` to test the Render deploy hook.
- The weekly data check finds weeks with cases in the wrong areas and weeks copied from the week
  before. It lists all of them, and fails without a redeploy when today's forecasts would use one
  (`docs/DATA.md`).
- `src/ndcu.py` reads the cases per area from the weekly PDF report of the National Dengue Control
  Unit and refuses a report whose numbers don't add up.
- `src/ndcu_update.py` downloads the newest weekly reports from ReliefWeb and collects them in one
  table. It fills weeks that were missed before and lists weeks without a report.
- `src/combine_data.py` joins that table to the denguedatahub history.
- `src/weather_update.py` adds the newest days to the weather table with one small request and
  corrects the last two weeks.
- The live link shows a title, a short text and a picture when it is shared in other apps.
### Changed
- The live service uses the weekly NDCU reports and current weather, from two tables in GitHub
  releases. Its forecasts start from December 2026 instead of August. The published results for 2021
  to 2025 are unchanged (`docs/DATA.md`).
- `/ready` also reports the checksum of the NDCU table (`ndcu_csv_sha256`).
- The data check runs on Mondays and Thursdays and keeps the live service current: it collects new
  reports and weather, checks the joined data, updates the two release tables and redeploys when there
  is new dengue data (`docs/DEPLOYMENT.md`).
- The dashboard opens with the 4-week forecast and no longer shows the 1-week forecast, whose week is
  already over when the data arrives. The API still serves all three.
- The dashboard always says that it is not an official Ministry of Health tool, not only when a
  forecast is stale.
- Only denguedatahub's newest weeks are skipped as "still being reported", and the API returns the
  real number of skipped weeks instead of a fixed 4.
### Fixed
- A redeploy now really picks up new case data. The download was part of a cached Docker `RUN`
  step, so a rebuild could reuse the old data and model; the Dockerfile now fetches the file with
  `ADD`, which notices a changed file (`docs/DEPLOYMENT.md`).
- The weekly data check asks the live service up to 7 times before giving up. On 21 December a
  single HTTP 502 made it skip the comparison, and the run still ended green. It now ends red if
  the live service can't be read, or if the deploy hook secret is missing (`docs/DEPLOYMENT.md`).
- Publishing a data table can no longer lose it. The old file was deleted before the new one was
  uploaded. Now the new file is uploaded and checked first, then the two swap names, and the previous
  table is kept (`src/publish_tables.py`).
- Browsers now check for a new version of the dashboard files before using a stored copy. Before, a
  returning visitor could get the new page with an old `app.js` for hours after a release.

## [1.7.0] - 2026-12-04
### Added
- The weekly data check compares the source data with what the live service was trained on
  (`/ready` provenance) and, when it changed and every check passed, triggers a Render deploy
  hook so the live forecasts retrain on the new weeks automatically. It also fails if the
  newest dengue week is after the pinned weather snapshot ends (`docs/DEPLOYMENT.md`).
### Fixed
- Weather downloads retry rate-limit (429) and server errors, respecting `Retry-After` (#26).
- Builds (Docker image and CI) use a pinned, SHA-256-checked weather snapshot from a GitHub
  release instead of the Open-Meteo API, whose free quota made the v1.6.0 deploy fail with
  HTTP 429. Every build now uses the same weather input (`docs/DATA.md`).
- The weekly data check now attaches its report to the "Data source is late" issue; each
  workflow step has its own summary file, so the issue body was empty before.
- The interval screen fails if any validated area is missing from the per-area results.

## [1.6.0] - 2026-12-04
### Added
- Offline alert diagnostics: training-only relative thresholds, model/persistence
  comparison, confusion counts and effective lead-time checks on 2016–2020. Under the
  four-week reporting-delay proxy, no alerts precede target-week start; no alert levels
  are adopted or deployed.
- Weekly data check flags unfinished reporting weeks and fails if one is older than the
  4-week skip the API uses (#23).
- Isolated Linux interval-validation workflow with environment/input hashes and public
  input snapshots in a 30-day artifact. Reference run 46941158554 confirms all three
  horizons fail the fixed rolling-calibration screen; intervals remain unadopted.
- Offline rolling calibration with a fixed 26-week window, explicit label-availability
  filtering and prewritten coverage/width/score screening. No horizon passed all gates
  in local validation; no intervals are adopted or deployed.
- Optional previous-year split calibration for offline interval validation, with target-date
  purging at both boundaries and a finite-sample widening correction. Local diagnostics show
  unstable coverage; interval adoption remains deferred.
- Offline v1.6 interval validation: 10th/90th-percentile models, training-only historical-range
  baseline, coverage/width/interval-score metrics and per-area diagnostics on 2016–2020 only.
  No interval models or endpoints are deployed; see `docs/INTERVAL_PLAN.md`.
- Data source audit (`python -m src.audit_source`): releases arrive 41–427 days after
  their newest week (median 75); 8 of 1,428 recent area-weeks changed between releases,
  all blanks filled in later. See docs/DATA_AUDIT.md.

## [1.5.0] - 2026-12-03
### Added
- Weather block features (v1.4 variant A); the 4-week forecast now uses them (`v3a`). Rain anomaly
  features (v1.4 variant B) were evaluated but are not served, computed per CV fold from training
  years only (leave-one-year-out for training rows); missing weather weeks filled with NaN and logged.
### Changed
- Horizons summary (`reports/horizons_summary.csv`) scores the feature set actually served per
  horizon, not just v1 vs v2; new `served` column.
### Fixed
- Manual weather-test reproductions write to a separate temporary directory, preserving the
  committed official final-test results.
- Repeated weather rows for the same area/date are invalidated with a warning, preventing duplicate
  readings from inflating rain totals or hiding a missing day. Other areas and weeks are unaffected.
- The v1.4 validation-year lock raises `ValueError` instead of using `assert` (asserts are
  skipped under `python -O`, which would have silently turned the lock off).

## [1.4.0] - 2026-11-30
### Added
- GET /forecasts batch endpoint (all areas in one call).
- Interactive tile-map dashboard at /.
- CI smoke test of the home page (/).
### Fixed
- GET /forecasts checks that every area agrees on `based_on_week` and `forecast_week_starting`
  before returning, raising a 500 with a clear message if they disagree.

## [1.3.0] - 2026-11-29
### Added
- API: data freshness — forecasts return `data_last_week`, `data_age_weeks`, `stale` and `warning`; a forecast is
  never withheld, only flagged (`freshness.max_data_age_weeks`, default 6).
- API: `GET /ready` — loads every served model and the data, returns 503 on failure, and reports provenance.
- Provenance recording at training time (`models/provenance.json`, `reports/provenance.json`): data checksums,
  git commit and training environment, surfaced via `/ready`.
- Weekly data check (`.github/workflows/data-check.yml`): validates the source data (columns, dates, non-negative
  integer cases, no duplicates, 26 areas, no reporting gap over 9 days); fails on malformed data; opens or updates
  a "Data source is late" GitHub issue when the newest week is too old.
- API: fixed-window per-IP rate limit (`rate_limit.per_minute`, default 60/min); `/health` and `/ready` are never
  limited. Returns 429 with a `Retry-After` header once the limit is hit.
- `docs/ROLLBACK.md`: how to roll back a bad deploy on Render.
- Horizon-aligned baselines: persistence, rolling level and seasonal naive reported per horizon
  (`reports/horizons_summary.csv`: `best_baseline`, `best_baseline_mae`, `lead_vs_best_pct`, `beats_best_baseline`).
- Macro-MAE (per-area, equal weight) and outbreak-week MAE (model vs persistence) per horizon
  (`reports/horizons_extra_by_year.csv`; `horizons_summary.csv`: `macro_model`, `macro_persistence`,
  `outbreak_mae_model`, `outbreak_mae_persistence`, `outbreak_lead_pct`).
### Changed
- API response fields added (`data_last_week`, `data_age_weeks`, `stale`, `warning`, `model_version`) — additive,
  non-breaking.
### Documentation
- Claims made more precise after an external review: weather result, fixed-size training, canonical environment,
  rolling-origin evaluation, baseline naming. README example response updated to the live v1.2.2 output.

## [1.2.2] - 2026-11-29
### Added
- CI `results` job: published numbers now come from a canonical Linux environment, same thread settings as the
  production image (`reports/environment.txt`).
### Fixed
- API forecast dates use the actual label week (`target_h{h}_week`) instead of assuming every reporting week is
  exactly 7 days; falls back to +7×h only when that label doesn't exist yet.
- README setup order now matches the CI `results` job exactly.
- Training is now deterministic: `early_stopping: false` and `max_iter: 100` in config, so every model always
  trains exactly 100 trees. With early stopping on (sklearn's default above 10,000 rows), each fold stopped
  anywhere between 57 and 100 trees depending on a small validation split, which amplified tiny floating-point
  differences between machines enough to flip the close 4-week weather decision between v1.2.1 and the first
  v1.2.2 CI run. Thread count (`OMP_NUM_THREADS`, `LOKY_MAX_CPU_COUNT`) was tested directly and has no effect.
### Changed
- Published results replaced by the CI numbers (deterministic training), which differ from the Mac-local numbers
  in v1.2.1 enough to change a decision: weather no longer passes the rule at any horizon (largest gain 2.30% at
  4 weeks, but only 2 of 5 years, against a 2%-and-3-of-5 bar). `model.serve` is now `{1: v1, 2: v1, 4: v1}`.
- Model vs baseline: 6.5% / 6.0% / 10.1% lower MAE at 1 / 2 / 4 weeks. 2023 (the largest outbreak year) now shows
  the model ahead of the baseline too (18.04 → 17.87), by a much smaller margin than the other years. Area win
  count is 22 of 26 in 2025 (up from 21: Hambanthota's tie became a win).

## [1.2.1] - 2026-11-29
### Fixed
- Cross-validation leak: the last 1–4 weeks of each training year (26 rows × horizon per fold) had labels inside the
  test year. Training rows are now kept only if their label week starts before the test year.
- Label weeks use the actual next reporting dates (reporting weeks are not always 7 days).
- Model choice uses unrounded MAE; per-year MAE was rounded to 0.1 before the decision.
### Changed
- 4-week forecasts still use v2 (case history + weather). With the corrected cross-validation, weather passes the
  rule at 4 weeks only narrowly: 2.56% lower MAE and better in 3 of 5 years, where one of the three wins (2022)
  is 0.05 cases per week. Rounded to 0.1 cases it would be 2 of 5. 1- and 2-week forecasts keep v1.
- Corrected published results: model vs baseline 5.2% / 6.1% / 11.9% lower MAE at 1 / 2 / 4 weeks; 21 of 26 areas in 2025.
- Config: `paths.model` replaced by `paths.models_dir`; removed reports/v1_vs_v2.csv (see reports/horizons_by_year.csv).
### Documentation
- Model card: non-smooth horizon paths, point forecasts only, retraining at build time.

## [1.2.0] - 2026-11-28
### Added
- Forecasts 1, 2 and 4 weeks ahead: `GET /forecast/{district}?weeks_ahead=` (default 1, so existing calls are unchanged).
- One model per horizon; the feature set per horizon is set in `configs/config.yaml` (`model.serve`).
- Pre-registered experiment plan (docs/EXPERIMENT_PLAN.md) and the weather rule as tested code.
- Horizon results: reports/horizons_summary.csv, reports/horizons_by_year.csv, chart 11.
### Changed
- 4-week forecasts use weather features (2.47% lower MAE, better in 4 of 5 years); 1- and 2-week forecasts do not.
### Fixed
- Final models no longer train on rows whose target week is still being reported (26 rows, week of 2026-08-10). This raises recent forecasts; for example Colombo's 1-week forecast moves from about 488 to 527 on the same machine, because the old model learned from a target week that was only partly reported.

## [1.1.0] - 2026-11-28
Weather experiment. The live API still serves the v1 model.

### Added
- Weather data pipeline: daily rain, temperature and humidity per health area from Open-Meteo (CC BY 4.0), with checks that every point lies in Sri Lanka and every area name matches the dengue data.
- Weekly weather features (rain in the last 4 weeks and the 4 weeks before, mean temperature and humidity) with a no-leakage unit test.
- v1 vs v2 comparison with the same time-series cross-validation, logged to MLflow and saved to `reports/v1_vs_v2.csv`.

### Changed
- README, model card and PRD report the result: weather lowered the average MAE by only 0.75% (rule set beforehand: at least 2% and better in 3 of 5 years), so it was not adopted for one-week forecasts. Next: multi-horizon forecasts in v1.2.0.

## [1.0.0] - 2026-11-28
First release: a next-week dengue forecast for 26 Sri Lankan health areas, live on Render.

### Added
- Data pipeline: download Ministry of Health weekly cases (denguedatahub, GPL-3), clean, and build lag, rolling, seasonal and target features.
- Baselines and expanding-window time-series cross-validation (test years 2021-2025).
- Gradient boosting model (HistGradientBoostingRegressor, absolute-error loss): average MAE 10.7 vs 11.3 for "same as last week", better in 23 of 26 areas in 2025.
- FastAPI service with `/health`, `/areas` and `/forecast/{district}`, forecasting from the latest fully reported week.
- Docker image, GitHub Actions CI (lint, tests, Docker build and container smoke test), central config, logging and MLflow experiment tracking.
- Product requirements (docs/PRD.md) and model card (docs/MODEL_CARD.md).
- Deployment on Render with auto-deploy from `main`; live demo and demo GIF in the README.

### Fixed
- Missing reporting weeks no longer shift lag features (a full area-by-week grid is built first).
- Docker builds no longer stall on small cloud CPUs (CPU threads limited to 1).
