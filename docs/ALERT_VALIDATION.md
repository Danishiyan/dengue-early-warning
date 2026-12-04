# Alert validation — local diagnostic (research, released in v1.6.0)

3 Dec 2026. Branch `feat/alert-backtest`, based on v1.5 commit `66f84cf`, independently
of the interval research branch. Rules committed before evaluation as `1f83018` in
`docs/ALERT_PLAN.md`. No alert thresholds were tuned after these results.

## Method and command

Fixed per-area training-target 75th/90th percentiles define low/medium/high relative
historical counts. Strictly above the 90th percentile is high; ties remain lower.
These are not official outbreak definitions or calibrated probabilities. Compare
the unchanged point model against current-case persistence using expanding windows
and purged label dates on 2016–2020 only. Classifications are retrospective; the
issue-time diagnostic separately subtracts the four-week reporting-delay proxy.

```bash
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 python -m src.alerts --output-dir /tmp/dengue-alert-validation-20261203
```

Artifacts outside Git: `alert_validation.csv` and `alert_areas.csv` in that new
temporary directory. No model files or official weather result files were changed.
These are Mac-local results; Linux reproduction is still outstanding.

## Classification results

Equal-weight means of yearly metrics; undefined ratios are left missing and excluded
from displayed means. Individual year and area counts are retained in the artifacts.

| Horizon | Method | High precision | High recall | F1 | False-positive rate |
|---|---|---:|---:|---:|---:|
| 1 | Model | 80.64% | 69.99% | 74.00% | 7.43% |
| 1 | Persistence | 74.87% | 76.97% | 75.80% | 13.42% |
| 2 | Model | 75.98% | 62.43% | 67.41% | 7.61% |
| 2 | Persistence | 68.89% | 72.33% | 70.24% | 14.26% |
| 4 | Model | 72.33% | 56.01% | 61.08% | 7.31% |
| 4 | Persistence | 59.40% | 65.78% | 60.87% | 17.19% |

The model is more selective: higher precision and lower false-positive rate, but
lower recall at all horizons. It is not an unqualified improvement over persistence.
Precision counts the share of issued high alerts that were high; recall counts the
share of actual high weeks detected. False-positive rate uses actual non-high weeks
as denominator and must not be confused with 1 − precision.

## Critical timing result

Issue date proxy = origin start date + 28 days. Positive lead requires target week's
actual start strictly AFTER issue time; zero lead is not an early warning.

| Nominal horizon | Median effective lead | Predictions before target start | High alerts before target start |
|---|---:|---:|---:|
| 1 week | −21 days | 0% | 0% |
| 2 weeks | −14 days | 0% | 0% |
| 4 weeks | 0 days | 0% | 0% |

Timely true positives and timely recall are zero for both methods at every horizon.
The delay policy consumes the nominal forecast horizon. Real publication/ingestion
could be later, so this simplified result cannot establish real-world early warning.
Source vintages are unavailable: revised labels and weather also limit the backtest.

## Decision

Do not ship these as operational early-warning alert levels. Preserve the protection
against incomplete recent counts. Making predictions from incomplete counts without
validating a reporting-delay/nowcasting model would create a different problem.

The current app should be described as a forecasting research demo with explicit
issue-time and stale-data limitations. Before operational alerts: obtain actual
reporting/availability histories, decide whether nowcasting or longer horizons are
feasible, and evaluate effective lead time plus acceptable missed-event/false-alarm
costs with domain input. No medical safety thresholds are established here.

Next: Linux reproduction of this fixed diagnostic, then consolidate the portfolio
story and release documentation. v1.5 is still subject to post-hackathon approval;
PR #15 and the interval draft are untouched. Do not claim alerts are deployed.

## Technical work record

- Added `src/alerts.py`: train-only thresholds, point-model/persistence comparison,
  nine-cell confusion counts, high-event metrics and actual-date lead calculations.
- Added nine tests in `tests/test_alerts.py`: threshold ties, invalid values, irregular
  dates, zero/negative lead, absent events, evaluation-year lock and training purge.
- First lint pass flagged a local lambda assignment; replaced it with a named helper.
- Ran the real saved-data diagnostic without evaluating 2021–2025.
- Updated README/model-card limitations and changelog to reflect findings.

Verification: **134 tests passed**, two existing non-failing library warnings;
Ruff lint/format and whitespace checks passed. This is 125 v1.5 tests plus nine
alert tests. The separate interval branch's tests are not removed: this branch was
created directly from v1.5, so its total differs from the interval branch's 146.
Outputs contain 30 summary and 780 per-area rows, all from 2016–2020.
