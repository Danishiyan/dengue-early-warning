# Model card: next-week dengue cases per health area (v1)

*Written on 26 Nov 2026 for v1. Figures come from `reports/` and are reproduced by `python -m src.train` and `python -m src.evaluate`.*

## Model details
| Item | Value |
|---|---|
| Task | Regression: predict next week's reported dengue cases for one health area |
| Algorithm | scikit-learn `HistGradientBoostingRegressor` |
| Loss | `absolute_error` (matches the reported metric, MAE) |
| Inputs (13) | this week's cases, `lag_1` … `lag_8`, `rolling_mean_4`, `week_sin`, `week_cos`, `district` (categorical) |
| Output | Expected cases next week (clipped at 0 in the API) |
| Seed | `random_state = 42` |
| Settings | `configs/config.yaml`; runs tracked with MLflow (`src/experiment.py`) |

## Intended use
- Give regional health teams and analysts an early signal of next week's dengue cases per area, to help plan mosquito control and hospital capacity.
- Compare areas and weeks alongside other information, not on its own.

## Out of scope
- Official outbreak declarations or any decision made without human review.
- Village-level or daily forecasts.
- Forecast horizons other than 1, 2 or 4 weeks ahead.
- Forecasts more than 4 weeks ahead.
- Use outside Sri Lanka or with data in a different format.

## Data
| Item | Value |
|---|---|
| Source | Ministry of Health weekly dengue cases via the `denguedatahub` R package (Thiyanga Talagala, GPL-3) |
| Coverage | 26 health areas (25 districts + Kalmunai), weekly, from 2010 (earlier years left out after EDA) |
| Rows used | 22,429 area-weeks with complete lag features (27 Feb 2010 – 7 Sep 2026) |
| Known issues | Latest 4 weeks are often revised (flagged `is_recent`, not used as targets); one missing week (Puttalam, 9 Feb 2026) is marked unknown and the rows that depend on it are dropped; the source's week start changed at New Year 2026 |

## Evaluation
- **Method:** time-series cross-validation. For each test year 2021–2025, train only on earlier years and predict every week of the test year, so the model never sees the future.
- **Metric:** MAE, the average size of the error in cases per area per week (lower is better).
- **Baseline:** "same as last week" (next week = this week), the strongest of three naive baselines.

### Results by test year
| Test year | Baseline MAE | Model MAE | Better? |
|---|---|---|---|
| 2021 | 7.1 | 6.9 | ✅ |
| 2022 | 12.1 | 11.0 | ✅ |
| 2023 | 18.0 | 17.8 | ✅ (largest outbreak year, by a small margin) |
| 2024 | 10.7 | 9.4 | ✅ |
| 2025 | 8.8 | 8.4 | ✅ |
| **Average** | **11.34** | **10.68** | 5.8% lower error |

### Results by area (2025)
The model beats the baseline in **21 of 26** areas. It is worse in five:

| Area | Cases in 2025 | Baseline MAE | Model MAE |
|---|---|---|---|
| Colombo | 12,072 | 35.3 | 39.1 |
| Gampaha | 7,711 | 20.3 | 23.1 |
| Batticaloa | 1,780 | 8.3 | 8.7 |
| Trincomalee | 1,064 | 5.2 | 5.4 |
| Hambanthota | 1,005 | 5.8 | 5.8 (tie) |

Full table: `reports/error_by_area_2025.csv`.

## Weather experiment (v1.1)
Four weekly weather features per area (Open-Meteo, CC BY 4.0) were tested with the same time-series CV. Rule set before the test: adopt only if the average MAE is ≥ 2% lower than v1 and lower in ≥ 3 of 5 years.

| | Baseline | v1 | v2 (+ weather) |
|---|---|---|---|
| Average MAE 2021–2025 | 11.34 | 10.68 | 10.62 (0.63% lower than v1) |
| Years better than v1 (exact) | | | 4 of 5 (2021, 2023, 2024, 2025) |
| 2023 (largest outbreak) | 18.04 | 17.78 | 17.75 |

Decision: **not adopted at 1 week**; the gain (0.63%) is well below the 2% bar even though 4 of 5 years win. The 1-week model stays on the v1 feature set (`model.serve: {1: v1, 2: v1, 4: v1}` in the config).

## Forecast horizons (v1.2)
v1.2.0 adds 1-, 2- and 4-week-ahead forecasts. Each horizon is a **separate model** trained directly on that horizon's target (the direct strategy, not recursive one-step forecasts, which would compound errors). Training uses only rows whose target week is fully reported, and the weather rule above is re-run per horizon to choose its feature set. Numbers below are from the CI `results` job (canonical environment, see **Correction (v1.2.2)**):

| Weeks ahead | Baseline (last week) | v1 (case history) | v2 (+ weather) | Weather gain | Years better | Served |
|---|---|---|---|---|---|---|
| 1 | 11.34 | 10.68 | 10.62 | 0.63% | 4 of 5 | v1 |
| 2 | 13.03 | 12.12 | 12.09 | 0.24% | 2 of 5 | v1 |
| 4 | 17.07 | 15.30 | 15.18 | 0.79% | 1 of 5 | v1 |

Weather does not pass the pre-registered rule at any horizon, and not narrowly: the largest gain is 0.79% at 4
weeks, well below the 2% bar, with only 1 of 5 years (2023) better there.

### Correction (v1.2.1)
Two issues were found in the first cross-validation. (1) A leak let the last 1–4 weeks of each training year train
on labels inside the test year; fixing it alone made weather fail at every horizon. (2) Label weeks were assumed to
be exactly 7 days apart, and years-better was decided on MAE rounded to 0.1 cases. Using the real label-week dates
(`src/features.py`'s `target_h{h}_week`) and comparing at full precision reversed the 4-week result again: weather
passed there, by a narrow margin (3 of 5 years, 2.56% gain), on the machine that produced v1.2.1. The rule itself
(≥ 2% gain **and** ≥ 3 of 5 years) was never changed.

### Correction (v1.2.2)
v1.2.1's 4-week result was computed on a Mac. Gradient boosting sums floating-point numbers in a different order
on different hardware, which is usually harmless but was enough to flip a result that close. v1.2.2 adds a CI job
that reproduces the published numbers in a canonical Linux environment (same thread settings as the production
image; `reports/environment.txt`) and treats that run as authoritative. There, weather passes only 1 of 5 years at
4 weeks (0.79% gain) — nowhere near the rule, confirming the "fragile" warning v1.2.1 gave for that result. All
three horizons now serve v1.

## Fairness and risk
- **Uneven quality across areas.** The model is weakest in Colombo and Gampaha, which together had about 39% of 2025's cases. Relying on it there could mean weaker early warnings where the most people are affected. Weather was tested at every horizon but never adopted (see **Weather experiment** and **Forecast horizons** above), so this is not mitigated; users in these areas should rely on the baseline or other signals.
- **Outbreak years.** The model's advantage over the baseline is smallest in 2023, the biggest outbreak year (18.04 → 17.78, about a 1.4% edge, versus 5.8% on average). Case history alone may not scale to an outbreak bigger than any seen so far.
- **Reporting quality.** The newest 4 weeks are still being reported, so the API forecasts from each area's latest fully reported week (`based_on_week`) and says how many weeks are pending (`weeks_still_being_reported`). Because of this delay, the forecast is for a week that has usually already started.
- No personal data is used; all data is aggregated counts per area and week.

## Limitations and next steps
- Weather does not pass the rule at any horizon; the canonical CI numbers are decisive (largest gain 0.79% at 4
  weeks, against a 2% bar). Three cross-validation issues (a leak, a rounding assumption, then a cross-platform
  floating-point difference) each flipped the 4-week decision in turn before landing here — see
  **Correction (v1.2.1)** and **Correction (v1.2.2)** above.
- Published numbers come from the CI `results` job (canonical Linux environment, `reports/environment.txt`).
  Other machines can differ by up to about 0.9 percentage points, which was enough to flip the close 4-week
  decision — see **Correction (v1.2.2)**.
- Before v1.2.0 the final model also trained on 26 rows (week of 2026-08-10) whose target week was still being reported. Fixed; cross-validation results are unchanged because those rows are from 2026.
- **Forecast paths may not be smooth.** Each horizon (1, 2, 4 weeks) has its own model trained separately (direct strategy), so the three forecasts for one area do not have to line up. Example (week of 2026-08-10, local run): Kandy 209.4 → 165.3 → 206.5. Read each forecast on its own, not as a trend line.
- **Point forecasts only.** The API returns one number without an uncertainty range. Typical error grows with the horizon (average MAE 10.68 at 1 week, 12.12 at 2 weeks, 15.30 at 4 weeks).
- **Retrained at every build.** The Docker build downloads the latest data and retrains, so forecasts can shift slightly between deployments (seen: up to about 2.4% for the 4-week Colombo forecast, likely from platform differences and updated weather data).
- **Per-area win counts are sensitive to small changes** (the CV fix flipped 2 of 26 areas).
- **Years-better is decided on MAE at full precision; rounding to 0.1 cases first changes the count at 1 and 4 weeks** (fixed before the results; `reports/horizons_summary.csv` keeps both).
- Try predicting the % change for large areas, where absolute errors are biggest.
- Compare every new version against v1 in MLflow (runs tagged `version = v1` / `v2`).

## Future work
- Prediction intervals with quantile loss (e.g. 10th–90th percentile).
- Versioned data snapshots and a stored model artefact instead of retraining at build time.

## Versioning
| Version | Date | Change |
|---|---|---|
| v1 | Nov 2026 | First model card: case-history features only |
| v1.1 | Nov 2026 | Weather features tested; not adopted (0.75% lower MAE, below the 2% rule) |
| v1.2 | Nov 2026 | 1-, 2- and 4-week-ahead forecasts, one model per horizon; weather adopted only at 4 weeks |
| v1.2.1 | Nov 2026 | Fixed a CV leak and a label-week/rounding issue; weather now passes only at 4 weeks (3 of 5 years, 2.56% gain) on the machine that produced this release, so `model.serve` was `{1: v1, 2: v1, 4: v2}` |
| v1.2.2 | Nov 2026 | Published numbers now come from a canonical CI environment; there weather fails at every horizon (1 of 5 years, 0.79% gain at best), so `model.serve` is `{1: v1, 2: v1, 4: v1}` |
