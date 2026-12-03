# Interval experiment: Linux reference run

Verified 3 Dec 2026 (Asia/Colombo). This completes reproduction of the initial
three-stage interval experiment; it does not approve intervals for deployment.

## Evidence

- [GitHub Actions run 46941158554](https://github.com/Danishiyan/dengue-early-warning/actions/runs/46941158554): successful.
- Evaluated commit: `79311e0a40d64b0b78093901dfefcec46e52c765`.
- Workflow: `.github/workflows/interval-validation.yml`, read-only repository token.
- Linux x86_64; Python 3.12.16, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5.
  `OMP_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`.
- Workflow checks Ruff and interval regression tests, downloads public inputs,
  builds features, then runs raw and static/rolling interval validation on 2016–2020.
  It does not invoke weather selection/final tests, point-model training, deployment
  or any interval evaluation on 2021–2025.
- Local full suite before the workflow commit: 146 passed, two existing non-failing
  library warnings. This workflow's tests cover the interval module; it is not a
  claim that the entire API/Docker test suite ran on this branch in Linux.

Artifact `15639522590`, named
`interval-validation-79311e0a40d64b0b78093901dfefcec46e52c765`, includes raw/rolling
summary and per-area CSVs, screen decisions, environment versions, input/config
hashes and public input snapshots. Retention is 30 days, expiring 1 Jan 2027 UTC;
this is not a permanent dataset archive. Downloaded verification copy:
`/tmp/dengue-interval-ci-46941158554` (temporary, not guaranteed persistent).
Artifact digest reported by GitHub:
`sha256:583d3a27bda283fb99c861ac1b3a86c779881cb9a1692459e0fbda1789808e0a`.

## Reference results

Equal-weight averages of the five yearly metrics. Raw in this table uses the same
fitted models as static and rolling calibration, with the previous year reserved.
The first full-training raw experiment is also preserved separately in the artifact.

| Horizon | Raw coverage | Static coverage | Rolling coverage | Raw width | Rolling width | Raw score | Rolling score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 74.55% | 79.89% | 81.33% | 39.75 | 48.26 | 135.29 | 133.43 |
| 2 | 70.81% | 77.88% | 80.11% | 40.94 | 57.11 | 181.03 | 172.45 |
| 4 | 65.87% | 76.07% | 79.09% | 40.12 | 64.45 | 216.51 | 202.02 |

| Horizon | Worst yearly coverage | Worst area's mean coverage | Worst yearly outbreak coverage | Failed gates |
|---|---:|---:|---:|---|
| 1 | 76.33% | 61.70% | 52.35% | Area, outbreak |
| 2 | 72.93% | 59.76% | 45.30% | Year, area, outbreak |
| 4 | 72.78% | 59.42% | 39.09% | Year, area, outbreak, width |

Four-week width is 1.607 times raw, above the prewritten 1.5 limit. ALL three
horizons fail the fixed screen, matching the local decision. Better aggregate
coverage does not establish reliable area/outbreak coverage. No window or gate
was adjusted after this run.

## Input identity and comparison limits

All four downloaded files were hashed locally and match the artifact manifest:

| File | SHA-256 |
|---|---|
| `data/raw/dengue_weekly.csv` | `60f264b2a9d2262a9efcdadcfd114eeb28a70494c5960cf4768ac6f01ddded20` |
| `data/external/weather_daily.csv` | `81bdc2c9906eaa3c680a4f97e0505920603c22b770de597cbd154db92c6c419c` |
| `data/processed/features.csv` | `70ddadd454d9d1185de009757373087b1e72bb298171e61dcd0e807d86d90f4f` |
| `configs/config.yaml` | `fd1d032b6a63074b565a79b4af0207491a2b9c427ad25c67da4ece373c147313` |

Dengue and config hashes match the saved local inputs; weather and feature-file
hashes differ. Therefore the numerical differences cannot be attributed solely to
Mac versus Linux. The source download is live, and reanalysis/weather coverage may
change. No claim is made that these bytes constitute an immutable future benchmark.

## Review decision and roadmap

The inspected code keeps fitting, calibration and evaluation roles distinct;
rolling eligibility uses actual target dates and the documented reporting-delay
proxy. Regression tests exercise date cutoffs, unavailable-target invariance,
window expiry, finite metrics and screening failures. Revised source data and
correlated observations still preclude a simple live coverage guarantee.

Initial v1.6 research is complete without interval adoption. Keep point forecasts
unchanged. Reopening interval research needs a new justified design/data rather than
additional tuning on the same validation years. Future alert-level work needs its
own prewritten evaluation and must not treat these intervals as calibrated outbreak
probabilities. v1.5 remains draft pending the owner's post-hackathon release approval.

## Work record

- Added the isolated workflow in commit `79311e0`; no existing CI workflow was changed.
- Verified the workflow run, downloaded artifact, inspected all summary/screen files,
  and checked input hashes. Raw output has 30 summary and 780 area rows; rolling
  output has 60 summary, 1,560 area and three screen rows.
- No model/data snapshots committed, official weather CSVs overwritten, merge or
  deployment performed. Documentation-only follow-up records the Linux findings.
