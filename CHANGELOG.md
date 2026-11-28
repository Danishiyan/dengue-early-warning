# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]
### Added
- Weather data pipeline (Open-Meteo, CC BY 4.0) and weekly weather features per health area.
- v1 vs v2 experiment with the same time-series cross-validation; see "Does weather help?" in the README.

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
