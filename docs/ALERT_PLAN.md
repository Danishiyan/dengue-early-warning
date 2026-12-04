# Alert backtest plan (research, released in v1.6.0)

Written 3 Dec 2026 before alert results. Offline research only; no operational
alerts or health advice. Based on v1.5 commit `66f84cf`; draft PR #15 is unchanged.
The separate interval experiment failed screening and is not used here.

## Fixed experiment

- Evaluate 2016–2020 only, expanding training windows, with the existing target-date
  purge. Use the configured point-model features at each horizon (v1 at 1/2 weeks,
  v3a weather at 4 weeks), unchanged model settings and seed. No threshold search.
- For each area/fold derive the 75th and 90th target percentiles from training only.
  Classify a value as high when strictly above the 90th percentile; medium when
  strictly above the 75th but not above the 90th; otherwise low. Ties stay lower.
  These relative historical levels are not official public-health thresholds,
  calibrated outbreak probabilities or claims that an area is safe.
- Classify the non-negative model prediction and the persistence prediction (current
  case count). Label the observed target with the SAME training-derived thresholds.
  Validate each forecast horizon independently.
- Report high-level precision, recall, F1, false positives, missed high weeks,
  false-positive rate, predicted-high count and actual-high count per year/area.
  Report all nine low/medium/high confusion counts. Precision is unavailable when
  there are no alerts; recall is unavailable when there are no actual highs. Never
  substitute a perfect score for missing events.

## Timing must be evaluated separately from classification accuracy

The API skips the last four reporting weeks. Use origin start_date + 28 days as a
simplified issue-date proxy, matching that policy; actual ingestion can be later.
Calculate lead_days = actual target_week − issue_date. Report the fraction of all
predictions and high alerts issued strictly before the target week starts, plus
min/median/max lead days and timely true positives. Do not call an accurate but
late retrospective classification an early warning. The equality case has zero
lead, not positive lead.

Under regular weekly dates, nominal 1/2/4-week horizons with this policy imply
−21/−14/0 days of lead to the target week's start. Verify against actual reporting
dates rather than silently treating nominal horizon as useful warning time.

## Decision boundary

This is a diagnostic experiment, not automatic adoption. Operational early-warning
use is blocked unless a defensible data-availability design provides positive lead
and a separate domain-reviewed performance/false-alarm policy is established. Do
not remove the reporting-delay protection merely to obtain positive lead: recent
counts are incomplete. Any nowcasting or longer-horizon alternative is new work
requiring evaluation and suitable data. Do not use rejected interval ranges as
outbreak probabilities.

Data are revised case reports and reanalysis weather, not historical availability
vintages. 2016–2020 is already used in project development; 2021–2025 has also informed
prior choices. Neither is a fresh independent test. Local results are diagnostic;
Linux reproduction is needed before publishing reference numbers. No API, dashboard,
model deployment, release date or official weather result changes in this milestone.
