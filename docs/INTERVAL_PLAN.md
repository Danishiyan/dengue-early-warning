# v1.6 prediction intervals — evaluation plan

Written 2 Dec 2026 before interval results. This branch depends on the v1.5 work in
draft PR #15; neither branch is approved for release.

## First milestone: offline validation

- Estimate the 10th and 90th percentiles with two histogram gradient-boosting models
  per horizon: a nominal 80% prediction interval. This is an empirical range, not
  a guaranteed probability or a confidence interval for the model's mean.
- Keep the v1.5 point models, features, seed, tree count and other settings fixed.
  Use case-history features at 1/2 weeks and weather blocks at 4 weeks.
- Use expanding training windows and validation years 2016–2020 only. Reuse the
  existing target-date purge: training labels must precede the validation window.
  Do not run the 2021–2025 evaluation in this milestone or tune against those years.
- The historical data are revised reports/reanalysis, not archived as-of vintages.
  Purging labels prevents boundary leakage but does not reproduce reporting delays
  and revisions in a real-time deployment. No real-time coverage guarantee is made.
- Clip both endpoints at zero and sort them if they cross. Report the raw crossing
  rate. Score the exact corrected bounds that a future API would display, without
  rounding. Do not force the existing point forecast inside the range.
- Compare against training-target 10th/90th percentiles per area (a simple historical
  range). Derive all baseline endpoints and outbreak thresholds from training only.
- Report coverage, mean width and interval score per horizon/year and area, plus
  outbreak coverage. Interval score = width + 2/0.2 times the distance of any missed
  observation outside the bounds; lower is better. Coverage alone rewards ranges
  that are too wide, so it is insufficient for adoption.
- Empty outbreak subsets have count zero and unavailable coverage, never 0% coverage.
- Fail clearly on empty folds, missing training areas, invalid targets or non-finite
  model predictions; do not silently omit hard cases.

## Decision after validation

This milestone is diagnostic and does not adopt intervals automatically. Inspect
undercoverage, width, crossing and outbreak performance before defining a separate
calibration/adoption protocol. Any changed approach must be documented before its
next evaluation. 2021–2025 has already informed project design and cannot be claimed
as an independent holdout even in later evaluation.

API, model persistence, provenance, dashboard and Docker integration follow only
after a defensible interval method is selected. Existing point forecasts and model
files remain unchanged. Linux CI is the official results environment; local results
are diagnostic only.

Reference: [scikit-learn quantile regression example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html).

## Calibration protocol (2 Dec 2026, before calibrated results)

The first local validation undercovered. Try one fixed split-calibration approach,
without changing tree settings or choosing a window after seeing its scores:

1. For evaluation year Y (still 2016–2020), reserve source year Y−1 for calibration.
   Keep calibration labels only if their actual target date precedes evaluation.
2. Fit quantile models using earlier source years only, with target dates strictly
   before the first calibration observation. Do not refit after calibration.
3. Correct raw endpoints as above. Calibration score for each observation is
   max(lower − target, target − upper, 0). Pool areas within each horizon/year.
4. Widen by the sorted score at rank ceil((n+1)*0.8), using one-based ranks. Fail
   when that rank exceeds n. Clamp the lower endpoint to zero; never shrink bounds.
5. Compare calibrated bounds to raw bounds from those SAME fitted models and to a
   historical range from fitting data only. Report calibration count and widening
   alongside coverage/width/score per year and area and outbreak coverage. The
   calibration experiment's raw model uses less training data than the first run;
   do not present their difference as the isolated effect of calibration.

This is a conservative, non-shrinking split-conformal-style correction inspired by
[Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222). Correlated
weekly observations, pooled areas, drift and revised source data violate the simple
exchangeability assumptions; nominal 80% is a target, not a live coverage guarantee.
No automatic adoption gate or test-year run is added. Review all five years and area
coverage before deciding whether further calibration research is justified.

## Third milestone: one rolling correction (2 Dec 2026, before results)

Previous-year calibration improved averages but was unstable around the epidemic.
Evaluate ONE fixed 26-calendar-week rolling window, pooled across areas, using the
same fitted models and year splits as milestone two. No window/threshold search.

- For origin week t, issue time is t + 28 days (the existing four-week reporting-delay
  approximation). A target observation becomes available at its target week + 28 days.
  Include only observations available STRICTLY BEFORE issue time, and no earlier
  than issue time minus 182 days. This is an explicit timing proxy, not vintage data.
- Eligible calibration history consists of the preceding year and earlier observations
  from the evaluation year, predicted by the frozen pre-calibration models. Never use
  model-fitting residuals. Late prior-year labels may enter once their availability
  date passes. Never refit the quantile models within evaluation.
- Use the same non-shrinking finite-sample rank as milestone two. Fail if there are
  fewer than four eligible scores. Report mean/min/max calibration counts and margins.
- Compare raw, static calibration and rolling calibration from the same models.
  Preserve all year/area/outbreak diagnostics. Changing an unavailable observation's
  target must not change earlier rolling margins; test this explicitly.

Provisional engineering screening criteria, fixed before running, PER HORIZON:
1. Equal-year mean coverage between 78% and 90%, and no year below 75%.
2. No area's equal-year mean coverage below 70%.
3. No year's outbreak coverage below 65% (empty outbreak subsets fail screening).
4. Mean width at most 1.5 times the raw mean width, and mean interval score no worse
   than raw (all means equal-weight across years).

These are project screening choices, not medical safety thresholds or statistical
proof. ALL must pass to be a candidate for Linux reproduction and further review;
passing does not authorize deployment. Failure ends this initial three-stage
interval experiment: document it rather than continuing to tune on these years.
Calibration/deployment can be revisited with fresh data and a new justified design.
