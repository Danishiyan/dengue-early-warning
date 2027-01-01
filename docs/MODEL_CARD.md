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
| Source | Ministry of Health weekly dengue cases via the `denguedatahub` R package (Thiyanga Talagala, GPL-3). The live service also uses the National Dengue Control Unit's weekly reports from 8 June 2026 ([DATA.md](DATA.md)); the results below don't |
| Coverage | 26 health areas (25 districts + Kalmunai), weekly, from 2010 (earlier years left out after EDA) |
| Rows used | 22,429 area-weeks with complete lag features (27 Feb 2010 – 7 Sep 2026) |
| Known issues | Latest 4 weeks are often revised (flagged `is_recent`, not used as targets); one missing week (Puttalam, 9 Feb 2026) is marked unknown and the rows that depend on it are dropped; the source's week start changed at New Year 2026 |

## Evaluation
- **Method:** time-series cross-validation. For each test year 2021–2025, train only on earlier years and predict every week of the test year, so the model never sees the future. Rolling-origin evaluation: each weekly forecast uses that week's observed cases, as it would in real use.
- **Metric:** MAE, the average size of the error in cases per area per week (lower is better).
- **Baseline:** "same as last week" (next week = this week), the strongest of three naive baselines.

### Results by test year
| Test year | Baseline MAE | Model MAE | Better? |
|---|---|---|---|
| 2021 | 7.1 | 6.9 | ✅ |
| 2022 | 12.1 | 11.0 | ✅ |
| 2023 | 18.0 | 17.9 | ✅ (largest outbreak year, by a small margin) |
| 2024 | 10.7 | 9.1 | ✅ |
| 2025 | 8.8 | 8.1 | ✅ |
| **Average** | **11.34** | **10.60** | 6.5% lower error |

### Results by area (2025)
The model beats the baseline in **22 of 26** areas. It is worse in three, and ties in one:

| Area | Cases in 2025 | Baseline MAE | Model MAE |
|---|---|---|---|
| Colombo | 12,072 | 35.3 | 35.3 (tie) |
| Gampaha | 7,711 | 20.3 | 22.0 |
| Batticaloa | 1,780 | 8.3 | 8.6 |
| Trincomalee | 1,064 | 5.2 | 5.6 |

Full table: `reports/error_by_area_2025.csv`.

## Weather experiment (v1.1)
Four weekly weather features per area (Open-Meteo, CC BY 4.0) were tested with the same time-series CV. Rule set before the test: adopt only if the average MAE is ≥ 2% lower than v1 and lower in ≥ 3 of 5 years.

| | Baseline | v1 | v2 (+ weather) |
|---|---|---|---|
| Average MAE 2021–2025 | 11.34 | 10.60 | 10.60 (0.05% lower than v1) |
| Years better than v1 (exact) | | | 2 of 5 (2024, 2025) |
| 2023 (largest outbreak) | 18.04 | 17.87 | 17.89 |

Decision: **not adopted at 1 week**; the gain (0.05%, effectively nothing) is well below the 2% bar. The 1-week model stays on the v1 feature set (`model.serve: {1: v1, 2: v1, 4: v1}` in the config).

## Forecast horizons (v1.2)
v1.2.0 adds 1-, 2- and 4-week-ahead forecasts. Each horizon is a **separate model** trained directly on that horizon's target (the direct strategy, not recursive one-step forecasts, which would compound errors). Training uses only rows whose target week is fully reported (under the four-week reporting-delay rule), and the weather rule above is re-run per horizon to choose its feature set. Numbers below are from the CI `results` job (canonical environment, fixed-size training, see **Correction (v1.2.2)**):

| Weeks ahead | Baseline (current-week persistence) | v1 (case history) | v2 (+ weather) | Weather gain | Years better | Served |
|---|---|---|---|---|---|---|
| 1 | 11.34 | 10.60 | 10.60 | 0.05% | 2 of 5 | v1 |
| 2 | 13.03 | 12.25 | 12.07 | 1.47% | 4 of 5 | v1 |
| 4 | 17.07 | 15.35 | 15.00 | 2.30% | 2 of 5 | v1 |

(The "Served" column records the v1.2 decision. Since v1.5.0 the 4-week forecast serves v3a — see **v1.5.0: weather for the 4-week forecast**.)

The v1.2 weather features (v2) do not pass the pre-registered rule at any horizon. At 4 weeks the gain alone (2.30%) would clear the 2%
bar, but only 2 of 5 years are better there, short of the 3-of-5 bar; both conditions are required. v1.5.0 later
adopted different weather features (v3a, 4-week blocks) at 4 weeks — see **v1.5.0: weather for the 4-week forecast**.

### Correction (v1.2.1)
Two issues were found in the first cross-validation. (1) A leak let the last 1–4 weeks of each training year train
on labels inside the test year; fixing it alone made weather fail at every horizon. (2) Label weeks were assumed to
be exactly 7 days apart, and years-better was decided on MAE rounded to 0.1 cases. Using the real label-week dates
(`src/features.py`'s `target_h{h}_week`) and comparing at full precision reversed the 4-week result again: weather
passed there, by a narrow margin (3 of 5 years, 2.56% gain), on the machine that produced v1.2.1. The rule itself
(≥ 2% gain **and** ≥ 3 of 5 years) was never changed.

### Correction (v1.2.2)
Our diagnosis: with early stopping on, the number of trees per fold varied from 57 to 100 at 1 week; changing the
thread count on a Mac changed nothing. `early_stopping="auto"` (scikit-learn's default once a training fold has
more than 10,000 rows) let each fold stop anywhere in that range depending on a small, noisy validation split,
which amplified tiny floating-point differences between machines enough to flip the close 4-week decision. v1.2.2
switches to fixed-size training (`early_stopping: false`, `max_iter: 100`, so every model always trains exactly
100 trees) and adds a CI job that publishes from a canonical Linux environment (`reports/environment.txt`). There,
weather manages only 2 of 5 years at 4 weeks (2.30% gain) — not close to the rule at any horizon, confirming the
"fragile" warning v1.2.1 gave for that result. All three horizons serve v1. This removes the variable stopping
point; small differences between CPU types remain (about 0.07 MAE at 1 and 4 weeks) but no longer change which
feature set passes the rule. Whether 100 trees is the best size has not been tested yet.

## Horizon-aligned baselines and outbreak weeks (v1.3)
Pre-registered: [docs/EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). Numbers from the CI `results` job.

**Three naive baselines per horizon**, not one: persistence (current-week cases, the baseline used above),
rolling level (mean of the last 4 weeks) and seasonal naive (the same week 52 weeks ago, same area).

| Weeks ahead | Persistence | Rolling level | Seasonal naive | Model |
|---|---|---|---|---|
| 1 | 11.34 | 12.10 | 27.92 | 10.60 |
| 2 | 13.03 | 14.08 | 27.67 | 12.25 |
| 4 | 17.07 | 17.65 | 27.19 | 15.35 |

Persistence is the strongest naive baseline at every horizon (`best_baseline` in `reports/horizons_summary.csv`);
the model beats it by 6.5% / 6.0% / 10.1% at 1 / 2 / 4 weeks.

**Outbreak weeks:** an area-week whose target is above that area's own 90th-percentile weekly cases, computed
from the fold's training years only (never the test year). 568 / 573 / 589 such weeks across 2021–2025, at
1 / 2 / 4 weeks.

| Weeks ahead | Model MAE | Persistence MAE | Model's lead |
|---|---|---|---|
| 1 | 27.02 | 27.62 | +2.2% |
| 2 | 33.90 | 32.37 | −4.7% |
| 4 | 44.03 | 44.63 | +1.4% |

On outbreak weeks the model is roughly on par with persistence, not clearly ahead — and behind it at 2 weeks.
The model's overall lead comes mostly from ordinary weeks, not outbreak weeks, which matters directly for an
early-warning use case (see **Limitations and next steps** below). Macro-MAE (average of per-area MAE, each of
the 26 areas counted once) equals the plain pooled MAE used throughout this card, because every area has the
same number of weeks in each test year.

## Operations (v1.3)
- **Stale-forecast rule:** forecasts are always returned, flagged `stale: true` with a `warning` string if the
  target week has already passed or the input data is older than `freshness.max_data_age_weeks` (6 weeks) —
  never withheld.
- **`/ready` vs `/health`:** `/health` only confirms the process is running. `/ready` loads every served model
  and the data, returns 503 on failure, and reports provenance.
- **Provenance:** every trained model records its data checksums (`dengue_rda_sha256`, `ndcu_csv_sha256`, `weather_csv_sha256`),
  git commit and training environment (Python, platform, scikit-learn version), surfaced via `/ready`.
- **Data check (twice a week):** a scheduled job collects and validates new reports and weather, failing on malformed data
  and opening a "Data source is late" GitHub issue when the newest week is too old.
- **Rate limit:** 60 requests per minute per client IP (`rate_limit.per_minute`); `/health` and `/ready` are
  exempt.

## v1.5.0: weather for the 4-week forecast
Pre-registered: [docs/EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) ("v1.4: weather follow-up"). Numbers from the CI
`results` job (`reports/v14_final.csv`, `reports/v14_outbreak.csv`).

**What v3a is.** Three 4-week weather blocks per area, added to the v1 case-history features: rain **sum** and
mean temperature / mean humidity (`rain_b1..b3`, `temp_b1..b3`, `humidity_b1..b3`) over weeks 0–3, 4–7 and 8–11
before the forecast week. A second variant, B (= A plus each rain block's deviation from that area's own normal
for the same weeks of the year, computed on training years only), was evaluated alongside it but is not served
anywhere — see **Decision** below.

**Pre-registered rule:** adopt the better variant at a horizon only if its average MAE on 2021–2025 is at least
2% lower than v1 **and** lower in at least 3 of the 5 test years, both at full precision (no rounding).

**Final test** (run once, per horizon, on the variant each horizon's validation step chose):

| Weeks ahead | Variant | MAE | v1 MAE | Gain | Years better (of 5) | Passes |
|---|---|---|---|---|---|---|
| 1 | B | 10.4923 | 10.6020 | 1.035% | 4 | FAIL |
| 2 | A | 12.0102 | 12.2488 | 1.948% | 4 | FAIL (not rounded up — 1.948% < 2%) |
| 4 | A | 15.0011 | 15.3515 | 2.283% | 4 | PASS |

**Outbreak-week MAE** (report only, not part of the adoption rule) at 4 weeks: 44.03 → 39.71 (−9.8%).

**Decision:** the 4-week forecast now serves v3a (variant A); 1 and 2 weeks stay on v1, case-history only.
Variant B (rain anomalies) was evaluated at every horizon but never selected over variant A
(`reports/v14_selection.csv`) and is not served at any horizon.

**Caveats:**
- The 2016–2020 validation mean is dominated by the 2017 epidemic year (around 58% of the five years' summed
  MAE), so the A-vs-B selection was effectively decided mostly by that one year.
- 2021–2025 were already used in earlier model versions (baseline and v1.2/v1.3 evaluations), so this is a
  one-time test of the v1.4 variants against those years, not an independent held-out test.
- The final test ran once inside normal CI by mistake (CI run 46284769469), before a review caught that normal
  CI would rerun it on every later push; it was removed from normal CI immediately afterward and has not been
  rerun since. The result is accepted and disclosed rather than discarded — see docs/EXPERIMENT_PLAN.md
  ("Final test record").

## Fairness and risk
- **Uneven quality across areas.** The model is weakest in Colombo and Gampaha, which together had about 39% of 2025's cases. Relying on it there could mean weaker early warnings where the most people are affected. Since v1.5.0 weather is used only at 4 weeks; the 1- and 2-week forecasts remain case-history only, so this weakness is not mitigated at those horizons. Per-area results for the v1.5.0 4-week model have not been measured, so no improvement in these areas is claimed; users there should rely on the baseline or other signals as well.
- **Outbreak years.** The model's advantage over the baseline is smallest in 2023, the biggest outbreak year (18.04 → 17.87, less than a 1% edge, versus 6.5% on average). Case history alone may not scale to an outbreak bigger than any seen so far.
- **Reporting quality.** The newest 4 weeks of denguedatahub are still being reported, so the API skips them and says how many weeks were skipped (`weeks_still_being_reported`). The weekly NDCU reports are complete from the start and are not skipped, but they come 5 to 9 days after the week ends. The 1-week forecast is therefore for a week that is already over, so the dashboard leaves it out; the API still serves it.
- **Two sources.** denguedatahub and the NDCU reports count some areas differently (for example 15% fewer cases in Gampaha and 29% more in Kurunegala in summer 2026), so an area's numbers can jump on 8 June 2026 without a real change. The model hasn't been evaluated on this mix yet.
- No personal data is used; all data is aggregated counts per area and week.

## Limitations and next steps
- **Nominal horizon is not operational warning lead.** The API skips four recent reporting
  weeks. An origin-plus-28-days issue proxy yields −21/−14/0 days median lead to target-week
  start at 1/2/4 weeks on the 2016–2020 alert validation. No evaluated high alerts arrived
  before target-week start under that proxy. Actual availability can be later; no historical
  as-of vintages are available. See [alert diagnostics](ALERT_VALIDATION.md). Operational
  alerts require a separately validated data-availability/nowcasting or horizon design.
- The v1.2 weather features did not pass the rule at any horizon (v1.5.0 later adopted different weather features at 4 weeks); for v1.2 the canonical CI numbers are decisive (largest gain 2.30% at 4
  weeks, but only 2 of 5 years, against a 2%-and-3-of-5 bar). Three cross-validation issues (a leak, a rounding
  assumption, then early-stopping variance amplifying a cross-platform floating-point difference) each flipped
  the 4-week decision in turn before landing here — see **Correction (v1.2.1)** and **Correction (v1.2.2)** above.
- Published numbers come from one canonical environment (the CI `results` job), chosen to match production. The
  data is still downloaded live, so results can change when the source data changes. Training uses fixed-size
  training (100 trees, early stopping off). A small difference remains between CPU types (e.g. an ARM Mac vs x86
  Linux), about 0.07 MAE at 1 and 4 weeks — see **Correction (v1.2.2)**. Thread count has no effect.
- At 4 weeks most models use all 100 trees, so more trees might help; not tuned yet.
- Before v1.2.0 the final model also trained on 26 rows (week of 2026-08-10) whose target week was still being reported. Fixed; cross-validation results are unchanged because those rows are from 2026.
- **Forecast paths may not be smooth.** Each horizon (1, 2, 4 weeks) has its own model trained separately (direct strategy), so the three forecasts for one area do not have to line up. Example (week of 2026-08-10, local run): Kandy 209.4 → 165.3 → 206.5. Read each forecast on its own, not as a trend line.
- **Point forecasts only.** The API returns one number without an uncertainty range. Typical error grows with the horizon (average MAE 10.60 at 1 week, 12.25 at 2 weeks, 15.00 at 4 weeks since v1.5.0; 15.35 before).
- **Retrained at every build.** The Docker build downloads the latest data and retrains, so forecasts can shift slightly between deployments (seen: up to about 2.4% for the 4-week Colombo forecast, likely from platform differences and updated weather data).
- **Per-area win counts are sensitive to small changes** (the CV fix flipped 2 of 26 areas; the early-stopping fix flipped one more, Hambanthota, from a tie to a win).
- **Years-better is decided on MAE at full precision; rounding to 0.1 cases first changes the count at 1 and 2 weeks** (fixed before the results; `reports/horizons_summary.csv` keeps both).
- **Outbreak weeks are the weak point at 1 and 2 weeks.** The served models' lead over persistence on outbreak weeks
  is +2.2% / −4.7% / +11.0% at 1 / 2 / 4 weeks, against an overall lead of 6.5% / 6.0% / 12.1%
  (`reports/horizons_summary.csv`). At 1 and 2 weeks the advantage comes mostly from ordinary weeks, and the model is
  behind persistence on outbreak weeks at 2 weeks — backwards for an early-warning tool. At 4 weeks the v1.5.0 weather
  model (v3a) improved outbreak-week MAE from 44.03 to 39.71 (v1 was +1.4% ahead of persistence there; see
  **Horizon-aligned baselines and outbreak weeks (v1.3)** and **v1.5.0**). Planned: prediction intervals and an
  alert-level backtest.
- **`seasonal_naive_h{h}` is an approximation.** It is built as "52 − h rows back" in the same area, not "52 − h
  calendar weeks back"; these differ whenever a 53rd ISO week or an irregular reporting gap falls inside that span.
  On the real data this affects 5.57% / 5.69% / 5.91% of its non-missing rows at 1 / 2 / 4 weeks (mostly off by 2
  days; a smaller group off by about 9 weeks, from a bigger gap). seasonal_naive is never the strongest baseline at
  any horizon, so this does not change any decision, but the metric itself is not exactly "a year ago."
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
| v1.2.2 | Nov 2026 | Switched to fixed-size training (100 trees, early stopping off) and published from a canonical CI environment; weather fails at every horizon there (2 of 5 years at 4 weeks, best case), so `model.serve` is `{1: v1, 2: v1, 4: v1}` |
| v1.3 | Nov 2026 | Horizon-aligned baselines (persistence/rolling level/seasonal naive) and macro + outbreak-week MAE reported; outbreak-week lead is much smaller than the overall lead. Data freshness (`stale`, `warning`), `/ready` + provenance, weekly data check, per-IP rate limit, rollback guide added. Served models unchanged. |
