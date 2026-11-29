"""Fold-aware rain anomaly features for v1.4 variant B (docs/EXPERIMENT_PLAN.md).

The normal for a (district, week_of_year) slot is the mean rain there. For TEST rows this is
the plain mean over every training year: a test row's own year is never one of the training
years, so there is nothing to leave out. For TRAINING rows, the row's own year is left out of
its own normal (leave-one-year-out, the same idea as target encoding): otherwise a training
row's anomaly would partly measure itself, something a test row's anomaly never does, and with
only a handful of training years per slot, one year can move the mean enough to matter. Leaving
it in would make training anomalies systematically smaller than test anomalies, which would
teach the model a pattern that only exists in training data.

Any future use of these features outside src.train.cross_validate's fold_transform must apply
add_rain_anomalies(train, test) the same way: fit normals on the fold's training rows only, and
apply the leave-one-year-out rule to training rows. Computing the normal from the full dataset
(train + test), or including a training row's own year in its own normal, would both leak
information the row would not have in production.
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

    Test rows use the mean over every training year. Training rows use the mean over every
    OTHER training year (leave-one-year-out; see the module docstring), computed from group
    sums and counts rather than a per-row loop: each row's own-year sum/count is subtracted
    from the (district, week_of_year) total. A (district, week_of_year) with no other year to
    compare against (or absent from train entirely) leaves rain_anom_b{k} as NaN;
    HistGradientBoostingRegressor can use that missing-ness directly, so it is never filled in.
    """
    train = train.copy()
    test = test.copy()

    train["week_of_year"] = week_of_year(train["start_date"])
    test["week_of_year"] = week_of_year(test["start_date"])
    train["_year"] = train["start_date"].dt.year

    group_cols = ["district", "week_of_year"]
    totals = train.groupby(group_cols)[RAIN_BLOCK_FEATURES].transform("sum")
    counts = train.groupby(group_cols)[RAIN_BLOCK_FEATURES].transform("count")
    own_year_totals = train.groupby([*group_cols, "_year"])[RAIN_BLOCK_FEATURES].transform("sum")
    own_year_counts = train.groupby([*group_cols, "_year"])[RAIN_BLOCK_FEATURES].transform("count")

    other_sum = totals - own_year_totals
    other_count = counts - own_year_counts
    train_normal = other_sum / other_count.where(other_count != 0)  # 0 other years -> NaN

    test_normals = train.groupby(group_cols)[RAIN_BLOCK_FEATURES].mean()
    test_key = pd.MultiIndex.from_arrays([test["district"], test["week_of_year"]])
    test_normal = test_normals.reindex(test_key).set_axis(test.index)

    for block, anom in zip(RAIN_BLOCK_FEATURES, RAIN_ANOMALY_FEATURES, strict=True):
        train[anom] = train[block] - train_normal[block]
        test[anom] = test[block] - test_normal[block]

    train = train.drop(columns=["week_of_year", "_year"])
    test = test.drop(columns="week_of_year")
    return train, test
