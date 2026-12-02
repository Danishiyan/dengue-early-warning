# v1.6 first validation — local diagnostic

**Follow-up:** [Linux reference run](INTERVAL_LINUX.md) completed 3 Dec 2026 and
confirmed the non-adoption decision. Earlier references below to pending Linux
reproduction describe the status at each local milestone.

Date: 2 Dec 2026. Branch: `feat/prediction-intervals`, based on v1.5 commit
`66f84cf984529a702f5852e4afc79dc896aa9e22`. Plan was written before this run in
`INTERVAL_PLAN.md`. No interval results were used to adjust the model settings.

## What ran

Two quantile models (0.1/0.9) per horizon and validation year, using the existing
100-tree settings and served features. Validation years: 2016–2020 only. Target-date
purging, zero clipping, crossing correction and a training-only per-area historical
range baseline are implemented in `src/intervals.py`.

Command (output directory must be new):

```bash
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 python -m src.intervals --output-dir /tmp/dengue-v16-validation-20261202
```

Output files: `interval_validation.csv` (30 horizon/year/method rows) and
`interval_areas.csv` (per-area diagnostics), in that temporary directory. These are
local generated artifacts, not committed official benchmark results. A temporary
Matplotlib cache was created because the default cache directory was not writable.

## Results

Equal-weight averages of the five yearly metrics, not pooled coverage. Lower
interval score is better; it penalizes both wide intervals and missed observations.
These Mac-local numbers are diagnostic, not canonical Linux results.

| Horizon | Method | Coverage | Mean width | Interval score | Outbreak coverage |
|---|---|---:|---:|---:|---:|
| 1 | Historical range | 64.16% | 54.60 | 318.09 | 0% |
| 1 | Quantile | 73.80% | 37.32 | 134.60 | 61.70% |
| 2 | Historical range | 64.10% | 54.69 | 319.25 | 0% |
| 2 | Quantile | 72.84% | 38.99 | 173.60 | 56.15% |
| 4 | Historical range | 63.84% | 54.81 | 320.91 | 0% |
| 4 | Quantile | 66.28% | 40.23 | 213.81 | 49.14% |

Historical-range outbreak coverage is zero by construction: an outbreak is defined
as exceeding that area's training 90th percentile, which is also the baseline's
upper bound. Do not present this as evidence that the quantile model has solved
outbreak detection. Raw quantile crossing rates averaged 0.0148%, 0%, 0.1027% at
1/2/4 weeks; scored bounds were ordered and clipped at zero.

## Decision and remaining work

Do not publish these as reliable 80% ranges. Coverage is below nominal at every
horizon and lower still during outbreaks. No API/schema changes, saved interval
models, version bump, Docker changes or deployment were made.

Next: write a time-ordered calibration protocol before computing new results.
Reserve calibration observations strictly after model fitting and before evaluation;
purge target-date boundaries at both splits. Investigate coverage versus width by
area and outbreak status. Temporal dependence and revised data mean calibration
must not be marketed as a guaranteed live coverage level. Keep 2021–2025 out of
this development milestone; those years have already influenced earlier project
choices and are not an independent holdout.

After calibration is assessed: reproduce in Linux, document an adoption decision,
then add model persistence/provenance, API fields, readiness checks, dashboard ranges
and Docker smoke tests. PR #15 remains draft; no merge or deployment without the
owner's post-hackathon approval.

## Verification and handoff record

- Full local suite: **135 passed**, two existing non-failing library warnings.
- Ruff lint/format and whitespace checks passed.
- Ten new cases cover scoring, crossing/clipping, invalid bounds/targets, the
  validation-year lock, empty folds and training-only fitting/baseline construction.
- Generated outputs contain only years 2016–2020: 30 summary rows and 780 area rows.
- Added `src/intervals.py`, `tests/test_intervals.py`, `docs/INTERVAL_PLAN.md` and
  this diagnostic report. Updated README roadmap and CHANGELOG unreleased section.
- New work is on a separate branch; it does not change the head or CI evidence for
  draft PR #15. No canonical CI result is claimed for this new branch yet.

## Second milestone: fixed previous-year calibration (2 Dec 2026)

Protocol was appended to `INTERVAL_PLAN.md` before running. For evaluation year Y,
source year Y−1 is reserved for calibration and earlier years fit the quantile
models. Both boundaries purge labels by actual target date. Models are never refit
on calibration data. A pooled, non-negative finite-sample correction widens the
bounds; tests verify the rank and prevent calibration/evaluation labels entering fit.

Run:

```bash
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 python -m src.intervals --calibrate --output-dir /tmp/dengue-v16-calibration-20261202
```

The same output filenames are written in the new directory. First-run artifacts
were not overwritten. There are 45 horizon/year/method rows and 1,170 area rows.
Only 2016–2020 is evaluated. These are local diagnostic results, not Linux benchmarks.

| Horizon | Raw coverage | Calibrated coverage | Raw width | Calibrated width | Raw score | Calibrated score | Calibrated outbreak coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 74.49% | 80.44% | 39.06 | 45.96 | 134.46 | 136.64 | 68.48% |
| 2 | 71.57% | 77.66% | 39.87 | 51.94 | 180.06 | 184.98 | 63.65% |
| 4 | 64.20% | 75.64% | 39.39 | 58.67 | 215.17 | 221.35 | 59.99% |

Each row averages five yearly metrics equally. Raw and calibrated here use the SAME
fitted models, with less fitting data than milestone one. Interval score worsened at
all horizons despite coverage increasing: widening has a cost.

### Instability hidden by the average

| Evaluation year | 1-week coverage | 2-week coverage | 4-week coverage |
|---|---:|---:|---:|
| 2016 | 74.38% | 69.59% | 64.66% |
| 2017 | 65.46% | 55.40% | 49.63% |
| 2018 | 97.12% | 98.82% | 99.11% |
| 2019 | 79.29% | 77.29% | 75.07% |
| 2020 | 85.95% | 87.20% | 89.72% |

At four weeks, the correction per side rose from 2.89 cases in 2017 to 71.45 in
2018, whose average interval width was 114.62 cases. This is consistent with an
annual calibration window reacting late to changing outbreak conditions; it is an
interpretation of these diagnostics, not a proven causal explanation.

Per-area coverage averaged over years falls below 80% for 12/26, 16/26 and 17/26
areas at 1/2/4 weeks. Minimum area coverage is 62.47%, 60.94%, 60.97%. Thus the
one-week aggregate exceeding 80% does not establish reliable coverage by area/year.

### Decision

Do not adopt this correction for the live API. Keep the raw and calibrated results
visible, rather than declaring success based on the one-week average. No test-year
search, point-model change, version bump, merge or deployment occurred.

Next research decision: predefine a limited adaptive calibration experiment and
its acceptance criteria, including worst-year/outbreak/area behavior and width,
before another run. Any rolling update must wait until target cases are actually
available under the reporting-delay rule. Repeated development on these validation
years must be disclosed. Canonical Linux reproduction and a separate adoption review
are still required before API/dashboard integration.

Implementation adds `calibration_split`, `calibration_margin` and the `--calibrate`
CLI option in `src/intervals.py`, plus four regression tests in
`tests/test_intervals.py`. API, saved models, Docker and PR #15 remain unchanged.

Verification for milestone two: **139 tests passed**, with the same two existing
library warnings; Ruff lint/format and whitespace checks passed. README now links
these diagnostics and states adoption is deferred; CHANGELOG records the optional
calibration path. No GitHub CI run is claimed for this branch.

## Third milestone: fixed rolling calibration (2 Dec 2026)

Rules were recorded BEFORE evaluation in commit `7c5f4f9`. One window only: 26
calendar weeks, pooled across areas. Models and fitting/calibration-year split are
unchanged from milestone two. For an origin date t, simulated issue time is t+28
days and a target becomes available at target_week+28 days. The availability cutoff
is strict: observations arriving exactly at issue time cannot be used. The lower
window boundary is inclusive. No fitting residuals enter the rolling pool.

```bash
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 python -m src.intervals --rolling --output-dir /tmp/dengue-v16-rolling-20261202
```

Generated 60 summary rows, 1,560 per-area rows and a three-row screening table
(`interval_screen.csv`), all outside Git. Existing diagnostic outputs and official
weather-result CSVs were not overwritten. There were 676 eligible area/week scores
per rolling window in this saved dataset. These are still Mac-local diagnostics.

| Horizon | Raw coverage | Rolling coverage | Raw width | Rolling width | Raw score | Rolling score |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 74.49% | 81.39% | 39.06 | 47.33 | 134.46 | 132.93 |
| 2 | 71.57% | 80.30% | 39.87 | 55.46 | 180.06 | 170.84 |
| 4 | 64.20% | 79.22% | 39.39 | 64.29 | 215.17 | 200.57 |

Equal-year averages, comparing the same fitted models. The historical/static
comparators reproduce milestone two's results. Average rolling outbreak coverage:
68.62%, 64.40%, 63.37% at 1/2/4 weeks.

| Horizon | Worst yearly coverage | Worst area's mean coverage | Worst yearly outbreak coverage | Failed screening rules |
|---|---:|---:|---:|---|
| 1 | 76.85% | 62.82% | 50.90% | Area, outbreak |
| 2 | 73.08% | 60.55% | 45.64% | Year, area, outbreak |
| 4 | 71.82% | 59.41% | 37.13% | Year, area, outbreak, width |

All three horizons FAIL the prewritten engineering screen. The four-week range is
about 1.63 times the raw width, above the 1.5 limit. Better overall coverage and
interval score do not justify claiming reliable 80% coverage for each area/year.

### Decision and next work

Close this initial three-stage interval experiment without adoption. Do not keep
trying windows until these same validation years pass. Retain the implementation
and transparent negative results for review. The API continues to serve point
forecasts, and no interval model files, version bump or deployment were produced.

Before reopening interval development, use independent methodological review and
new data or a separately justified design. Canonical Linux reproduction remains
outstanding; local results alone cannot authorize adoption. v1.7 alert work must
have its own backtesting plan and must not claim calibrated outbreak probabilities
from these rejected ranges. The v1.5 release remains subject to PR #15's existing
post-hackathon approval gate.

### Implementation record

- `src/intervals.py`: rolling history/availability filtering, `--rolling`, fixed
  screening rules, complete/finite metric checks, window counts and margin summaries.
- `tests/test_intervals.py`: seven new cases for future-target invariance, window
  expiry, strict availability boundary, too few matured labels, failed gates,
  incomplete area years and non-finite screening metrics.
- One new test initially failed because its fixture multiplied a pandas datetime
  array by 1. Corrected that fixture; this was not a model/data failure.
- README/CHANGELOG updated to state that the initial experiment failed screening.
- No changes to PR #15, main, saved point models or the live service.

Verification: **146 tests passed**, same two existing non-failing library warnings;
Ruff lint/format and whitespace checks passed. This branch has no new canonical CI
result. The pre-run plan and implementation are separate commits for auditability.
