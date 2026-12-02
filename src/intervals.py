"""Offline interval validation only; see docs/INTERVAL_PLAN.md."""

import argparse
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


def validate_horizon(data, horizon, years=VALIDATION_YEARS):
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
        for name, (lower, upper) in (("quantile", predicted), ("historical_range", baseline)):
            lo, hi, _ = corrected_bounds(lower, upper)
            metrics = interval_metrics(actual, lower, upper)
            metrics.update(
                horizon=horizon,
                year=year,
                method=name,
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
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for diagnostic CSVs; must not already exist",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, areas = [], []
    for horizon in HORIZONS:
        summary, by_area = validate_horizon(load_training_data(horizon), horizon)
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
