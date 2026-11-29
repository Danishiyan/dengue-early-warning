"""Fold-aware rain anomaly features for v1.4 variant B (docs/EXPERIMENT_PLAN.md).

Any future use of these features outside src.train.cross_validate's fold_transform must apply
add_rain_anomalies(train, test) the same way: fit the normal on the fold's training rows only,
then map it onto both train and test. Computing the normal from the full dataset (train + test)
would leak the test year's own weather into its own anomaly.
"""

import pandas as pd

RAIN_BLOCK_FEATURES = ["rain_b1", "rain_b2", "rain_b3"]
RAIN_ANOMALY_FEATURES = ["rain_anom_b1", "rain_anom_b2", "rain_anom_b3"]


def week_of_year(start_date: pd.Series) -> pd.Series:
    """ISO week of year, with week 53 folded into 52 (same convention as src.features.clean)."""
    return start_date.dt.isocalendar().week.astype(int).clip(upper=52)


def add_rain_anomalies(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each rain block minus that area's normal for the same week of year, from train only.

    The normal (mean per district and week_of_year) is computed once from the training rows,
    then mapped onto both train and test, so a test row never influences its own anomaly. A
    (district, week_of_year) absent from train leaves rain_anom_b{k} as NaN for every matching
    row; HistGradientBoostingRegressor can use that missing-ness directly, so it is never filled in.
    """
    train = train.copy()
    test = test.copy()

    train["week_of_year"] = week_of_year(train["start_date"])
    test["week_of_year"] = week_of_year(test["start_date"])

    normals = train.groupby(["district", "week_of_year"])[RAIN_BLOCK_FEATURES].mean()

    for frame in (train, test):
        key = pd.MultiIndex.from_arrays([frame["district"], frame["week_of_year"]])
        normal = normals.reindex(key).set_axis(frame.index)
        for block, anom in zip(RAIN_BLOCK_FEATURES, RAIN_ANOMALY_FEATURES, strict=True):
            frame[anom] = frame[block] - normal[block]

    train = train.drop(columns="week_of_year")
    test = test.drop(columns="week_of_year")
    return train, test
