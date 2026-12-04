"""Offline interval validation only; see docs/INTERVAL_PLAN.md."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import time_series_folds
from src.features import HORIZONS
from src.train import FEATURE_SETS, SERVE, load_training_data, make_model

VALIDATION_YEARS = (2016, 2017, 2018, 2019, 2020)
ALPHA = 0.2


def corrected_bounds(lower, upper):
    """Non-negative, ordered bounds; retain the raw crossing indicator for diagnostics."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if lower.shape != upper.shape or lower.ndim != 1 or not len(lower):
        raise ValueError("Bounds must be non-empty one-dimensional arrays of equal length")
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("Bounds must be finite")
    return (
        np.maximum(0, np.minimum(lower, upper)),
        np.maximum(0, np.maximum(lower, upper)),
        lower > upper,
    )


def interval_metrics(target, lower, upper):
    """Coverage, width and proper interval score for nominal 80% bounds."""
    lower, upper, crossed = corrected_bounds(lower, upper)
    target = np.asarray(target, dtype=float)
    if target.shape != lower.shape or not np.isfinite(target).all() or (target < 0).any():
        raise ValueError("Targets must be finite, non-negative and match bounds")
    width = upper - lower
    score = width + (2 / ALPHA) * (np.maximum(lower - target, 0) + np.maximum(target - upper, 0))
    return {
        "count": len(target),
        "coverage": float(((target >= lower) & (target <= upper)).mean()),
        "mean_width": float(width.mean()),
        "interval_score": float(score.mean()),
        "crossing_rate": float(crossed.mean()),
    }


def calibration_margin(target, lower, upper):
    """Finite-sample rank of non-negative misses; never shrink an interval."""
    interval_metrics(target, lower, upper)  # validate shapes, finite values and targets
    lower, upper, _ = corrected_bounds(lower, upper)
    target = np.asarray(target, dtype=float)
    scores = np.maximum(0, np.maximum(lower - target, target - upper))
    rank = math.ceil((len(scores) + 1) * (1 - ALPHA))
    if rank > len(scores):
        raise ValueError("Too few calibration observations for the requested coverage")
    return float(np.sort(scores)[rank - 1])


def calibration_split(train, year):
    """Reserve Y-1 from already evaluation-purged training data; purge fit labels too."""
    calibration = train[train["year"] == year - 1]
    if calibration.empty:
        raise ValueError(f"Empty calibration window for {year}")
    fit = train[
        (train["year"] < year - 1) & (train["target_week"] < calibration["start_date"].min())
    ]
    if fit.empty:
        raise ValueError(f"Empty fitting window for {year}")
    return fit, calibration


def rolling_margins(history, issue_times):
    """Use only matured labels from the preceding 182 days, pooled across areas."""
    margins, counts = [], []
    if history["available_at"].isna().any() or pd.isna(issue_times).any():
        raise ValueError("Calibration availability and issue dates must be present")
    for issue in issue_times:
        eligible = history[
            (history["available_at"] < issue)
            & (history["available_at"] >= issue - pd.Timedelta(days=182))
        ]
        if len(eligible) < 4:
            raise ValueError("Too few available rolling calibration observations")
        margins.append(calibration_margin(eligible["target"], eligible["lower"], eligible["upper"]))
        counts.append(len(eligible))
    return np.asarray(margins), np.asarray(counts)


def screen_rolling(summary, areas, expected_areas):
    """Apply the fixed engineering screen; this never authorizes adoption.

    expected_areas: every district that was validated. Checking against it catches a district
    that is missing from the per-area results entirely (a low-coverage area could otherwise
    vanish and let the screen pass).
    """
    decisions = []
    for horizon in HORIZONS:
        rolling = summary[(summary.horizon == horizon) & (summary.method == "rolling")]
        raw = summary[(summary.horizon == horizon) & (summary.method == "quantile")]
        per_area = areas[(areas.horizon == horizon) & (areas.method == "rolling")]
        if set(rolling.year) != set(VALIDATION_YEARS) or set(raw.year) != set(VALIDATION_YEARS):
            raise ValueError("Screening requires every validation year")
        metric_columns = ["coverage", "mean_width", "interval_score"]
        if (
            len(rolling) != 5
            or len(raw) != 5
            or not np.isfinite(pd.concat([rolling, raw])[metric_columns].to_numpy()).all()
        ):
            raise ValueError("Screening requires one finite result per method/year")
        area_years = per_area.groupby("district").year.agg(set)
        if set(area_years.index) != set(expected_areas):
            missing = sorted(set(expected_areas) - set(area_years.index))
            raise ValueError(f"Screening requires every expected area; missing: {missing}")
        if per_area.empty or any(years != set(VALIDATION_YEARS) for years in area_years):
            raise ValueError("Screening requires every validation year for each area")
        if (
            per_area.duplicated(["district", "year"]).any()
            or not np.isfinite(per_area.coverage).all()
        ):
            raise ValueError("Invalid per-area screening results")
        area_coverage = per_area.groupby("district").coverage.mean()
        checks = {
            "mean_coverage_ok": 0.78 <= rolling.coverage.mean() <= 0.90,
            "year_coverage_ok": rolling.coverage.min() >= 0.75,
            "area_coverage_ok": not area_coverage.empty and area_coverage.min() >= 0.70,
            "outbreak_coverage_ok": rolling.outbreak_coverage.notna().all()
            and rolling.outbreak_coverage.min() >= 0.65,
            "width_ok": rolling.mean_width.mean() <= 1.5 * raw.mean_width.mean(),
            "score_ok": rolling.interval_score.mean() <= raw.interval_score.mean(),
        }
        decisions.append(dict(horizon=horizon, **checks, candidate=all(checks.values())))
    return pd.DataFrame(decisions)


def validate_horizon(data, horizon, years=VALIDATION_YEARS, calibrate=False, rolling=False):
    """Fit on earlier labels only; evaluate two quantiles and a training-only baseline."""
    if tuple(years) != VALIDATION_YEARS:
        raise ValueError("Interval validation must use exactly 2016–2020")
    if horizon not in HORIZONS:
        raise ValueError("Unsupported horizon")
    features = FEATURE_SETS[SERVE[horizon]]
    summaries, areas = [], []
    for year, train, test in time_series_folds(data, test_years=years):
        if train.empty or test.empty:
            raise ValueError(f"Empty training or validation fold for {year}")
        for frame in (train, test):
            targets = frame["target"].to_numpy(dtype=float)
            if not np.isfinite(targets).all() or (targets < 0).any():
                raise ValueError("Invalid targets in interval fold")
        calibration = None
        if calibrate or rolling:
            train, calibration = calibration_split(train, year)
        models = [make_model().set_params(loss="quantile", quantile=q) for q in (0.1, 0.9)]
        predicted = [
            model.fit(train[features], train["target"]).predict(test[features]) for model in models
        ]
        grouped = train.groupby("district", observed=True)["target"]
        baseline = [
            test["district"].map(grouped.quantile(q)).to_numpy(dtype=float) for q in (0.1, 0.9)
        ]
        threshold = test["district"].map(grouped.quantile(0.9)).to_numpy(dtype=float)
        if not np.isfinite(threshold).all():
            raise ValueError("Validation area has no training history")
        actual = test["target"].to_numpy(dtype=float)
        outbreak = actual > threshold
        methods = [("quantile", predicted), ("historical_range", baseline)]
        margin = 0.0
        margins, counts = np.zeros(len(test)), np.zeros(len(test), dtype=int)
        if calibration is not None:
            calibration_predictions = [model.predict(calibration[features]) for model in models]
            margin = calibration_margin(calibration["target"], *calibration_predictions)
            lower, upper, _ = corrected_bounds(*predicted)
            methods.append(("calibrated", (np.maximum(0, lower - margin), upper + margin)))
            if rolling:
                history = data[(data["year"] >= year - 1) & (data["year"] <= year)].copy()
                history["lower"], history["upper"] = [
                    model.predict(history[features]) for model in models
                ]
                history["available_at"] = history["target_week"] + pd.Timedelta(days=28)
                issue_times = test["start_date"] + pd.Timedelta(days=28)
                # Calculate once per origin, then map to all areas in original row order.
                origins = issue_times.drop_duplicates()
                by_origin, count_by_origin = rolling_margins(history, origins)
                margins = issue_times.map(dict(zip(origins, by_origin, strict=True))).to_numpy()
                counts = issue_times.map(
                    dict(zip(origins, count_by_origin, strict=True))
                ).to_numpy()
                methods.append(("rolling", (np.maximum(0, lower - margins), upper + margins)))
        for name, (lower, upper) in methods:
            lo, hi, _ = corrected_bounds(lower, upper)
            metrics = interval_metrics(actual, lower, upper)
            metrics.update(
                horizon=horizon,
                year=year,
                method=name,
                calibration_count=float(counts.mean())
                if name == "rolling"
                else (len(calibration) if name == "calibrated" else 0),
                calibration_count_min=int(counts.min()) if name == "rolling" else 0,
                calibration_count_max=int(counts.max()) if name == "rolling" else 0,
                calibration_margin=float(margins.mean())
                if name == "rolling"
                else (margin if name == "calibrated" else 0.0),
                calibration_margin_min=float(margins.min()) if name == "rolling" else 0.0,
                calibration_margin_max=float(margins.max()) if name == "rolling" else 0.0,
                outbreak_count=int(outbreak.sum()),
                outbreak_coverage=float(
                    ((actual[outbreak] >= lo[outbreak]) & (actual[outbreak] <= hi[outbreak])).mean()
                )
                if outbreak.any()
                else np.nan,
            )
            summaries.append(metrics)
            for area in test["district"].unique():
                mask = (test["district"] == area).to_numpy()
                areas.append(
                    dict(
                        horizon=horizon,
                        year=year,
                        method=name,
                        district=area,
                        **interval_metrics(
                            actual[mask], np.asarray(lower)[mask], np.asarray(upper)[mask]
                        ),
                    )
                )
    return pd.DataFrame(summaries), pd.DataFrame(areas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibrate", action="store_true", help="Reserve the previous year for calibration"
    )
    parser.add_argument(
        "--rolling",
        action="store_true",
        help="Compare fixed 26-week rolling calibration (includes static calibration)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for diagnostic CSVs; must not already exist",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, areas, expected_areas = [], [], set()
    for horizon in HORIZONS:
        data = load_training_data(horizon)
        expected_areas.update(data["district"].unique())
        summary, by_area = validate_horizon(
            data, horizon, calibrate=args.calibrate, rolling=args.rolling
        )
        summaries.append(summary)
        areas.append(by_area)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.output_dir / "interval_validation.csv", index=False)
    area_results = pd.concat(areas, ignore_index=True)
    area_results.to_csv(args.output_dir / "interval_areas.csv", index=False)
    if args.rolling:
        decisions = screen_rolling(summary, area_results, expected_areas)
        decisions.to_csv(args.output_dir / "interval_screen.csv", index=False)
        print(decisions.to_string(index=False))
    print(
        summary.groupby(["horizon", "method"])[
            ["coverage", "mean_width", "interval_score", "crossing_rate", "outbreak_coverage"]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
