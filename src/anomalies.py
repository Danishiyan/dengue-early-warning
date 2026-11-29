"""Fold-aware rain anomaly features for v1.4 variant B (docs/EXPERIMENT_PLAN.md).

The seasonal slot is (district, week_of_year), where week_of_year is the EXISTING column from
src.features.clean -- the source reporting week, with week 53 folded into 52 -- and year is the
EXISTING source `year`, the same one the CV folds use. Neither is recomputed here: an earlier
draft derived week_of_year from start_date via the ISO calendar, which disagrees with the source
week in about 96% of rows (reporting weeks start on Saturday, ISO weeks on Monday); that run (CI
46282634544) was discarded before its numbers were seen (docs/EXPERIMENT_PLAN.md, "Anomaly
definition").

Averaging happens in two steps so every year counts equally regardless of how many rows it
contributes to a slot (a 53-week year has two rows at week_of_year=52, week 52 and week 53):
first the mean within each (district, week_of_year, year), then the mean of those per-year means
across years. For TEST rows that is the plain mean over every training year: a test row's own
year is never one of the training years, so there is nothing to leave out. For TRAINING rows,
the row's own year is left out of its own normal (leave-one-year-out on the source year, the same
idea as target encoding): otherwise a training row's anomaly would partly measure itself, which a
test row's anomaly never does, and with only a handful of training years per slot, one year can
move the mean enough to matter.

Any future use of these features outside src.train.cross_validate's fold_transform must apply
add_rain_anomalies(train, test) the same way: fit normals on the fold's training rows only, using
the source week_of_year/year columns, with leave-one-year-out for training rows.
"""

import pandas as pd

RAIN_BLOCK_FEATURES = ["rain_b1", "rain_b2", "rain_b3"]
RAIN_ANOMALY_FEATURES = ["rain_anom_b1", "rain_anom_b2", "rain_anom_b3"]
SLOT = ["district", "week_of_year"]


def add_rain_anomalies(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each rain block minus that area's normal for the same source reporting week.

    Returns copies of train and test with every input column unchanged (week_of_year and year
    included) plus the 3 rain_anom_b{k} columns. A slot with no other year to compare against
    (or absent from train entirely) leaves rain_anom_b{k} as NaN; HistGradientBoostingRegressor
    can use that missing-ness directly, so it is never filled in.
    """
    train = train.copy()
    test = test.copy()

    # Mean within each (district, week_of_year, year): a 53-week year's week 52 and week 53
    # rows collapse into one value, so the year counts once below, not twice.
    per_year = train.groupby([*SLOT, "year"], observed=True)[RAIN_BLOCK_FEATURES].mean()

    totals = per_year.groupby(level=SLOT, observed=True).transform("sum")
    counts = per_year.groupby(level=SLOT, observed=True).transform("count")
    own_present = per_year.notna()
    other_sum = totals - per_year.where(own_present, 0.0)
    other_count = counts - own_present.astype(int)
    train_loo = other_sum / other_count.where(other_count != 0)  # 0 other years -> NaN

    test_normals = per_year.groupby(level=SLOT, observed=True).mean()

    train_key = pd.MultiIndex.from_arrays([train["district"], train["week_of_year"], train["year"]])
    train_normal = train_loo.reindex(train_key).set_axis(train.index)

    test_key = pd.MultiIndex.from_arrays([test["district"], test["week_of_year"]])
    test_normal = test_normals.reindex(test_key).set_axis(test.index)

    for block, anom in zip(RAIN_BLOCK_FEATURES, RAIN_ANOMALY_FEATURES, strict=True):
        train[anom] = train[block] - train_normal[block]
        test[anom] = test[block] - test_normal[block]

    return train, test
