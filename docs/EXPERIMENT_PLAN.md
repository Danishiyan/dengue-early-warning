# Experiment plan: multi-horizon forecasts (release v1.2.0)

*Written on 28 Nov 2026, **before** any multi-horizon code or results, so the decision rules cannot be tuned to the results.*

## Question
How far ahead can the model warn, and does weather add more value as the warning time grows?

v1.1.0 showed that weather adds almost nothing **one week** ahead (0.75% lower MAE), because this week's cases already predict next week well (autocorrelation 0.96). It did help in the 2023 outbreak year. Rain takes several weeks to turn into cases, so weather should matter more for longer horizons.

## Hypothesis
The error reduction from weather features increases with the forecast horizon.

## Set-up
| Item | Choice |
|---|---|
| Horizons | h = 1, 2 and 4 weeks ahead |
| Target | cases in week t + h for the same area |
| Strategy | Direct: one model per horizon (not recursive, which compounds errors) |
| Rows used | Only rows whose target week t + h is fully reported (not one of the newest 4 weeks) |
| Feature sets | v1 = case history; v2 = v1 + 4 weather features (unchanged from v1.1.0) |
| Model | HistGradientBoostingRegressor, absolute-error loss, random_state 42 (unchanged) |
| Evaluation | Expanding-window time-series CV, test years 2021-2025 (unchanged) |
| Metric | MAE in cases per area per week |
| Baseline | Persistence: cases in week t + h = cases in week t |

## Decision rules (fixed now)
For **each** horizon h separately:
1. **Model vs baseline:** the horizon is offered in the API only if the chosen model has a lower average MAE than persistence.
2. **Weather:** v2 is used for horizon h only if its average MAE is **at least 2% lower** than v1 **and** lower in **at least 3 of the 5** test years. Otherwise v1 is used.

Also reported, without changing the decision: MAE per area in 2025 for Colombo, Gampaha and Trincomalee, and a chart of MAE against horizon for the baseline, v1 and v2.

## Release
Adding an optional `weeks_ahead` parameter (default 1) does not break existing API calls, so under Semantic Versioning this is a minor release, **v1.2.0**. "v1" and "v2" in this document name the **feature sets**, not releases.

## Results (added after the experiment)
- v1.2.0: weather passed at 4 weeks (4 of 5 years, rounded MAE). A CV leak was then found and fixed, which dropped
  4 weeks to 2 of 5 years (not adopted at any horizon). Using the real label-week dates and comparing MAE at full
  precision instead of rounded to 0.1 cases reversed that again: 4 weeks passed at 3 of 5 years, 2.56% gain, on the
  machine that produced v1.2.1 — flagged there as a fragile, narrow result. v1.2.1 changed the comparison to full
  precision after results were known (a corrective change). Frozen from now on: full precision, strict less-than,
  no rounding before comparison.
- v1.2.2: our diagnosis — with early stopping on, the number of trees per fold varied from 57 to 100 at 1 week;
  changing the thread count on a Mac changed nothing. The varying tree count was amplifying tiny floating-point
  differences between machines enough to flip the close 4-week decision. With fixed-size training (100 trees,
  early stopping off), published from one canonical environment (the CI `results` job) chosen to match
  production, weather passes only 2 of 5 years at 4 weeks (2.30% gain, largest of the three horizons) — nowhere
  near the rule. Weather did not meet the pre-registered rule, so it is not used at any horizon; this experiment
  (one model per setting, five yearly test folds) does not establish whether the small effect is real, and the
  hypothesis (weather adds more value at longer horizons) is not supported. The source data is still downloaded
  live, so these numbers can change when it changes.
  Model vs baseline (canonical CI numbers): 6.5% / 6.0% / 10.1% lower MAE at 1 / 2 / 4 weeks.

## v1.3: horizon-aligned baselines (written before results)
- Baselines for a target h weeks ahead: current-week persistence (cases at t), rolling level (mean of cases t−3..t),
  seasonal naive (cases at t+h−52, same area).
- The headline compares the model with the strongest (lowest average MAE) baseline per horizon.
- If the served model does not beat it on average MAE at a horizon, this is reported as beats_best_baseline = false
  in reports/horizons_summary.csv and stated in the README. The model is not changed to win.
- Official numbers come from the CI results job.

## v1.3: macro-MAE and outbreak-week MAE (written before results)
- Macro-MAE: average of per-area MAE (each of the 26 areas counts once), per test year, then averaged over years.
- Outbreak week: an area-week whose target is above that area's 90th percentile of weekly cases in the fold's
  TRAINING years (training data only). Outbreak-week MAE = MAE on those test weeks only.
- Both reported for the served model and current-week persistence at every horizon. Reported, not used to choose models.

## v1.4: weather follow-up (written 29 Nov 2026, before any code or results)
- Question: do longer weather lags improve forecasts, especially in outbreak weeks?
- Variants (only these two): A = rain sum, mean temperature and mean humidity in three blocks (weeks t−3..t,
  t−7..t−4, t−11..t−8). B = A + each rain block minus that area's normal for the same weeks of the year, computed on
  training years only.
- Selection: compare A and B on validation test years 2016–2020 (same expanding-window CV, same model settings);
  pick the lower average MAE. The 2021–2025 test years are not used for selection.
- Final test: run the chosen variant ONCE on 2021–2025 per horizon. Adopt it at a horizon only if average MAE is at
  least 2% lower than v1 AND lower in at least 3 of 5 years (full precision, strict less-than). Also report
  outbreak-week MAE. Official numbers from the CI results job. If it fails, the served models stay unchanged.
- Availability: every weather feature for week t uses only days up to the end of week t (end_date). A test will
  check this for every block in both variants before any results are computed.
- Data timing: weather arrives a few days after each day; dengue counts need ~4 weeks to be fully reported, so the
  weather for week t is available when week t's forecast can be made.
- Limitation: the backtest uses archive (reanalysis) weather, which is revised after first release; real-time
  values may differ slightly, so live performance could be somewhat worse than the backtest.
- Production stays on the v1 case-history models unless the final test meets the adoption rule.

### Selection details (added 29 Nov 2026, before any v1.4 results)
- Selection is per horizon (1, 2, 4 weeks), because the final test and served models are per horizon.
- Score = average MAE over test years 2016-2020, full precision. B is chosen only if strictly lower than A; a tie goes to A (simpler).
- Official selection numbers come from the CI results job (Linux x86), not a local run.
- 2021-2025 is not touched for v3a/v3b until the final test (piece 4).

### Anomaly definition (added 29 Nov 2026, before final-test results)
- seasonal week = the source reporting week (week 53 folded into 52); year = the source `year` (the same as the CV folds)
- each year weighted equally (average within a year first, then across years); training rows use leave-one-year-out
- an earlier draft used ISO weeks, which differ from the source week in ~96% of rows (reporting weeks start on Saturday); its validation run (CI 46282634544) was discarded. The decision to discard it was made before its numbers were seen.
- the 2016-2020 mean is dominated by the 2017 epidemic year; the rule is not changed, and per-year numbers will be reported.

### Final test record (29 Nov 2026)
- Ran once in normal CI run 46284769469 on commit 34da05b, before a review pointed out that normal CI would rerun
  it; it was then removed from normal CI. A local run on the developer's Mac happened in the same task; its
  numbers were not used (non-canonical environment). No rerun after the results.
- Results: 1 week B 1.035% gain, 4/5 years -> fail; 2 weeks A 1.948%, 4/5 -> fail (not rounded); 4 weeks A
  2.283%, 4/5 -> PASS. Outbreak-week MAE at 4 weeks: 44.03 -> 39.71 (report only).
- Decision per the pre-registered rule: v1.5.0 serves v3a at 4 weeks; 1 and 2 weeks stay v1 (v1.4.0 had
  already shipped the tile-map dashboard by the time this was released, so the weather decision ships as v1.5.0).
- Caveats: 2.28% is close to the 2% bar; one run, one dataset; 2021-2025 was used in earlier evaluations and the
  v1.4 idea came from them, so this is a one-time test of the v1.4 variants, not an independent test; backtest
  uses reanalysis weather.
