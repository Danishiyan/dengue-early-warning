# Experiments and results history

The full experiment write-ups behind the one-page summary in the main [README](../README.md):
every result, correction and "what I learned" note, in the order they happened.

## Contents
- [Does weather help? (v1.1.0)](#does-weather-help-v110)
- [Early warning: 1, 2 and 4 weeks ahead (v1.2)](#early-warning-1-2-and-4-weeks-ahead-v12)
- [Baselines and outbreak weeks (v1.3)](#baselines-and-outbreak-weeks-v13)
- [Key findings from exploration (EDA)](#key-findings-from-exploration-eda)
- [Baselines](#baselines)
- [Model results](#model-results)
- [Experiment tracking](#experiment-tracking)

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
The decision rules were written in [docs/EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) before any results: use weather (v2) only if
average MAE is at least 2% lower than without it (v1) AND better in at least 3 of 5 test years.

| Weeks ahead | Baseline (current-week persistence) | v1 (case history) | v2 (+ weather) | Weather gain | Years better | Served |
|---|---|---|---|---|---|---|
| 1 | 11.34 | 10.60 | 10.60 | 0.05% | 2 of 5 | v1 |
| 2 | 13.03 | 12.25 | 12.07 | 1.47% | 4 of 5 | v1 |
| 4 | 17.07 | 15.35 | 15.00 | 2.30% | 2 of 5 | v1 |

Numbers are from the CI `results` job: a canonical Linux environment, same thread settings as the production
image (`reports/environment.txt`), with early stopping off so every model uses exactly 100 trees. The rule needs
**both** conditions: at 4 weeks the 2.30% gain alone would pass, but only 2 of 5 years do, so v1 is still served.

![MAE by forecast horizon](../reports/figures/11_mae_by_horizon.png)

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
Pre-registered before results: [docs/EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). Full detail: [docs/MODEL_CARD.md](MODEL_CARD.md).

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

## Key findings from exploration (EDA)
Full analysis: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb)

![Weekly dengue cases in Sri Lanka](../reports/figures/01_national_weekly_cases.png)

- **Outbreaks vary hugely by year:** 2017 was the worst (174,687 cases, >10,000 in one week). 2006–2008 look under-reported and the latest weeks are incomplete, so training will use 2010 onwards.
- **Two seasons a year:** cases peak in Jan–Feb and Jun–Aug, following Sri Lanka's two monsoons.
- **Areas peak at different times:** Jaffna peaks only in January (north-east monsoon); Colombo and Kandy peak in July (south-west monsoon) → the model needs area-specific features.
- **Very uneven burden:** Colombo alone has 21.9% of cases and the top 3 areas 43% → errors are evaluated per area.
- **Recent weeks are the best predictors:** autocorrelation is 0.96 at 1 week and 0.79 at 4 weeks but only 0.07 at 52 weeks → lags of 1–8 weeks as features; weather will be added to predict outbreak size.

![Seasonal pattern by area](../reports/figures/04_seasonality_by_area.png)

## Baselines
Every model must beat these simple forecasts. Evaluated with **expanding-window time-series cross-validation**: train on all earlier years, test on one year (2021–2025), so the model never sees the future. Rolling-origin evaluation: each weekly forecast uses that week's observed cases, as it would in real use.

| Baseline | Rule | MAE (avg 2021–2025) |
|---|---|---|
| Same as last week | next week = this week | **11.3** |
| Mean of last 4 weeks | average of the last 4 weeks | 12.1 |
| Same week last year | value 52 weeks earlier | 27.9 |

MAE = mean absolute error in cases per area per week (lower is better). "Same as last week" is the bar the ML model has to beat.

![Baseline MAE by year](../reports/figures/06_baseline_mae.png)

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

![Forecasts for Colombo, Kandy and Jaffna in 2025](../reports/figures/07_forecasts_2025.png)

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

![MLflow comparing the v1 baseline and model runs](../reports/figures/09_mlflow_compare.png)

Runs are stored locally in `mlruns/` (not in Git).
