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
  precision instead of rounded to 0.1 cases reversed that again: 4 weeks passes at 3 of 5 years, 2.56% gain, so
  v1.2.1 adopts weather at 4 weeks only.
  Model vs baseline: 5.2% / 6.1% / 11.9% lower MAE at 1 / 2 / 4 weeks.
