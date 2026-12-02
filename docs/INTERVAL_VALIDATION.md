# v1.6 first validation — local diagnostic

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
