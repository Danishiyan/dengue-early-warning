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


def validate_horizon(data, horizon, years=VALIDATION_YEARS, calibrate=False):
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
        if calibrate:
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
        if calibration is not None:
            calibration_predictions = [model.predict(calibration[features]) for model in models]
            margin = calibration_margin(calibration["target"], *calibration_predictions)
            lower, upper, _ = corrected_bounds(*predicted)
            methods.append(("calibrated", (np.maximum(0, lower - margin), upper + margin)))
        for name, (lower, upper) in methods:
            lo, hi, _ = corrected_bounds(lower, upper)
            metrics = interval_metrics(actual, lower, upper)
            metrics.update(
                horizon=horizon,
                year=year,
                method=name,
                calibration_count=0 if calibration is None else len(calibration),
                calibration_margin=margin if name == "calibrated" else 0.0,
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
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for diagnostic CSVs; must not already exist",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, areas = [], []
    for horizon in HORIZONS:
        summary, by_area = validate_horizon(
            load_training_data(horizon), horizon, calibrate=args.calibrate
        )
        summaries.append(summary)
        areas.append(by_area)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.output_dir / "interval_validation.csv", index=False)
    pd.concat(areas, ignore_index=True).to_csv(args.output_dir / "interval_areas.csv", index=False)
    print(
        summary.groupby(["horizon", "method"])[
            ["coverage", "mean_width", "interval_score", "crossing_rate", "outbreak_coverage"]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
