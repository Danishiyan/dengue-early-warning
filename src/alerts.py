"""Offline relative alert-level and issue-time diagnostics; see docs/ALERT_PLAN.md."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import time_series_folds
from src.config import load_config
from src.features import HORIZONS
from src.train import FEATURE_SETS, SERVE, load_training_data, make_model

VALIDATION_YEARS = (2016, 2017, 2018, 2019, 2020)


def alert_levels(values, medium_threshold, high_threshold):
    """Relative historical levels: 0=low, 1=medium, 2=high; ties remain lower."""
    values, medium, high = np.broadcast_arrays(
        np.asarray(values, dtype=float),
        np.asarray(medium_threshold, dtype=float),
        np.asarray(high_threshold, dtype=float),
    )
    if values.ndim != 1 or not len(values):
        raise ValueError("Alert inputs must be non-empty one-dimensional arrays")
    if not all(np.isfinite(x).all() and (x >= 0).all() for x in (values, medium, high)):
        raise ValueError("Alert inputs must be finite and non-negative")
    if (medium > high).any():
        raise ValueError("Medium threshold cannot exceed high threshold")
    return np.where(values > high, 2, np.where(values > medium, 1, 0))


def lead_days(start_dates, target_dates, reporting_delay_weeks=4):
    """Lead to target week's start using the documented origin+delay issue proxy."""
    start = pd.Series(pd.to_datetime(start_dates)).reset_index(drop=True)
    target = pd.Series(pd.to_datetime(target_dates)).reset_index(drop=True)
    if len(start) != len(target) or start.empty or start.isna().any() or target.isna().any():
        raise ValueError("Origin and target dates must be present and aligned")
    if reporting_delay_weeks < 0 or (target <= start).any():
        raise ValueError("Targets must follow origins and reporting delay must be non-negative")
    return (target - start - pd.Timedelta(weeks=reporting_delay_weeks)).dt.days.to_numpy()


def alert_metrics(actual, predicted, lead):
    """Count classification and timing separately; undefined ratios stay NaN."""
    actual, predicted, lead = map(np.asarray, (actual, predicted, lead))
    if (
        actual.ndim != 1
        or not len(actual)
        or actual.shape != predicted.shape
        or actual.shape != lead.shape
    ):
        raise ValueError("Alert metric inputs must be non-empty aligned arrays")
    if (
        not np.isin(actual, [0, 1, 2]).all()
        or not np.isin(predicted, [0, 1, 2]).all()
        or not np.isfinite(lead).all()
    ):
        raise ValueError("Invalid alert levels or lead times")
    truth, alerts, timely = actual == 2, predicted == 2, lead > 0
    tp = int((truth & alerts).sum())
    fp = int((~truth & alerts).sum())
    fn = int((truth & ~alerts).sum())
    tn = int((~truth & ~alerts).sum())

    def ratio(n, d):
        return n / d if d else np.nan

    result = dict(
        count=len(actual),
        actual_high=int(truth.sum()),
        predicted_high=int(alerts.sum()),
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=ratio(fp, fp + tn),
        timely_fraction=float(timely.mean()),
        timely_high_fraction=ratio(int((timely & alerts).sum()), int(alerts.sum())),
        timely_true_positive=int((truth & alerts & timely).sum()),
        timely_recall=ratio(int((truth & alerts & timely).sum()), int(truth.sum())),
        lead_days_min=float(lead.min()),
        lead_days_median=float(np.median(lead)),
        lead_days_max=float(lead.max()),
    )
    for observed in range(3):
        for forecast in range(3):
            result[f"actual_{observed}_predicted_{forecast}"] = int(
                ((actual == observed) & (predicted == forecast)).sum()
            )
    return result


def validate_alerts(data, horizon, years=VALIDATION_YEARS):
    if tuple(years) != VALIDATION_YEARS:
        raise ValueError("Alert validation must use exactly 2016–2020")
    if horizon not in HORIZONS:
        raise ValueError("Unsupported horizon")
    summaries, area_rows = [], []
    for year, train, test in time_series_folds(data, test_years=years):
        if train.empty or test.empty:
            raise ValueError(f"Empty alert fold for {year}")
        for frame in (train, test):
            target = frame["target"].to_numpy(dtype=float)
            if not np.isfinite(target).all() or (target < 0).any():
                raise ValueError("Invalid target in alert fold")
        grouped = train.groupby("district", observed=True).target
        thresholds = [
            test.district.map(grouped.quantile(q)).to_numpy(dtype=float) for q in (0.75, 0.9)
        ]
        actual = alert_levels(test.target, *thresholds)
        features = FEATURE_SETS[SERVE[horizon]]
        model = make_model().fit(train[features], train.target)
        prediction = model.predict(test[features])
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite alert model prediction")
        prediction = np.maximum(0, prediction)
        lead = lead_days(test.start_date, test.target_week, load_config()["data"]["recent_weeks"])
        for method, values in [("model", prediction), ("persistence", test.cases)]:
            predicted = alert_levels(values, *thresholds)
            summaries.append(
                dict(
                    horizon=horizon,
                    year=year,
                    method=method,
                    **alert_metrics(actual, predicted, lead),
                )
            )
            for area in test.district.unique():
                mask = (test.district == area).to_numpy()
                area_rows.append(
                    dict(
                        horizon=horizon,
                        year=year,
                        method=method,
                        district=area,
                        **alert_metrics(actual[mask], predicted[mask], lead[mask]),
                    )
                )
    return pd.DataFrame(summaries), pd.DataFrame(area_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for offline diagnostic CSVs"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, areas = [], []
    for horizon in HORIZONS:
        summary, by_area = validate_alerts(load_training_data(horizon), horizon)
        summaries.append(summary)
        areas.append(by_area)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.output_dir / "alert_validation.csv", index=False)
    pd.concat(areas, ignore_index=True).to_csv(args.output_dir / "alert_areas.csv", index=False)
    print("Equal-year averages (undefined ratios excluded):")
    print(
        summary.groupby(["horizon", "method"])[
            [
                "precision",
                "recall",
                "f1",
                "false_positive_rate",
                "timely_fraction",
                "timely_high_fraction",
                "timely_recall",
                "lead_days_median",
            ]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
