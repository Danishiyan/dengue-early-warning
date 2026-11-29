# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.2.2] - 2026-11-29
### Added
- CI `results` job: published numbers now come from a canonical Linux environment, same thread settings as the
  production image (`reports/environment.txt`).
### Fixed
- API forecast dates use the actual label week (`target_h{h}_week`) instead of assuming every reporting week is
  exactly 7 days; falls back to +7×h only when that label doesn't exist yet.
- README setup order now matches the CI `results` job exactly.
### Changed
- Published results replaced by the CI numbers, which differ from the Mac-local numbers in v1.2.1 enough to change
  a decision: weather no longer passes the rule at any horizon (largest gain 0.79% at 4 weeks, 1 of 5 years,
  against a 2%/3-of-5 bar). `model.serve` is now `{1: v1, 2: v1, 4: v1}`.
- Model vs baseline: 5.8% / 7.0% / 10.4% lower MAE at 1 / 2 / 4 weeks. 2023 (the largest outbreak year) now shows
  the model ahead of the baseline too (18.04 → 17.78), by a smaller margin than the other years. Area win count
  unchanged at 21 of 26 in 2025.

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
