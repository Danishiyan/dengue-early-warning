"""v1.4 weather follow-up: validation-year selection (piece 3) and the one final test (piece 4).

See docs/EXPERIMENT_PLAN.md "v1.4" and its addenda: selection compares A and B on validation
years 2016-2020 only (select_variant raises ValueError if validation_years is not exactly that
list, so this module can never evaluate v3a/v3b on 2021-2025, or on a partial or substituted set
of years, by accident). final_test is the only function allowed to use 2021-2025, and it has
already run exactly once (docs/EXPERIMENT_PLAN.md, "Final test record") -- it must never run
again, and the CLI's `final` subcommand (manual reproduction only) is not called by CI.
"""

import argparse
import logging
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.anomalies import add_rain_anomalies
from src.baselines import mae, time_series_folds
from src.config import load_config
from src.experiment import outbreak_threshold, weather_wins
from src.features import HORIZONS
from src.log import setup_logging
from src.train import FEATURE_SETS, cross_validate, load_training_data, make_model

logger = logging.getLogger(__name__)

CONFIG = load_config()
REPORTS_DIR = CONFIG["paths"]["reports"]
SELECTION_CSV = REPORTS_DIR / "v14_selection.csv"
VALIDATION_YEARS = [2016, 2017, 2018, 2019, 2020]
FINAL_TEST_YEARS = [2021, 2022, 2023, 2024, 2025]  # matches config evaluation.test_years


def pick_variant(mean_a: float, mean_b: float) -> str:
    """B wins only if strictly lower than A; a tie (or A lower) goes to A, the simpler variant."""
    return "B" if mean_b < mean_a else "A"


def select_variant(horizon: int, validation_years: list[int] = VALIDATION_YEARS) -> dict:
    """Compare v3a and v3b on validation_years; B wins only if strictly lower, else A."""
    if validation_years != VALIDATION_YEARS:
        raise ValueError(
            f"select_variant must use exactly the pre-registered validation years "
            f"{VALIDATION_YEARS} (2021-2025 is reserved for the final test), got {validation_years}"
        )

    data = load_training_data(horizon)
    results_a = cross_validate(data, FEATURE_SETS["v3a"], test_years=validation_years)
    results_b = cross_validate(
        data,
        FEATURE_SETS["v3b"],
        fold_transform=add_rain_anomalies,
        test_years=validation_years,
    )

    for results, label in [(results_a, "A"), (results_b, "B")]:
        if not np.isfinite(results["model"]).all():
            raise ValueError(
                f"variant {label} produced a non-finite MAE for horizon {horizon}: "
                f"{results['model'].to_dict()}"
            )

    mean_a = results_a["model"].mean()
    mean_b = results_b["model"].mean()
    chosen = pick_variant(mean_a, mean_b)

    return {
        "horizon": horizon,
        "a": results_a["model"],
        "b": results_b["model"],
        "a_mean": mean_a,
        "b_mean": mean_b,
        "chosen": chosen,
    }


def read_chosen_variant(horizon: int, selection_path: Path | None = None) -> str:
    """The variant ('A' or 'B') piece 3 chose for this horizon, from reports/v14_selection.csv."""
    selection_path = selection_path if selection_path is not None else SELECTION_CSV
    if not selection_path.exists():
        raise FileNotFoundError(
            f"{selection_path} not found; run selection for every horizon first "
            "(python -m src.weather_followup)."
        )
    selection = pd.read_csv(selection_path)
    row = selection[(selection["horizon"] == horizon) & selection["chosen"]]
    if row.empty:
        raise ValueError(f"No chosen variant recorded for horizon {horizon} in {selection_path}")
    return row["variant"].iloc[0]


def outbreak_mae_by_year(
    data: pd.DataFrame,
    features: list[str],
    fold_transform: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]
    | None = None,
) -> pd.Series:
    """Outbreak-week MAE per test year (2021-2025 by default), honoring fold_transform.

    An outbreak week is a test row whose target is above that area's 90th-percentile target in
    the fold's training rows (src.experiment.outbreak_threshold). fold_transform, if given, is
    applied before fitting so v3b's leave-one-year-out rain anomalies are built on the same
    training rows the model actually sees -- the same rule src.train.cross_validate follows.
    Report only; this never affects the pass/fail decision.
    """
    rows = {}
    for year, train, test in time_series_folds(data):
        if fold_transform is not None:
            train, test = fold_transform(train, test)
        model = make_model().fit(train[features], train["target"])
        test = test.copy()
        test["_pred"] = model.predict(test[features])

        threshold = outbreak_threshold(train)
        outbreak = test["target"] > test["district"].map(threshold)
        outbreak_test = test[outbreak]
        rows[year] = mae(outbreak_test["target"], outbreak_test["_pred"])
    return pd.Series(rows)


def final_test(horizon: int) -> dict:
    """The ONE final test of the piece-3-chosen variant against v1, on 2021-2025.

    This is the only function in this module that touches 2021-2025 (select_variant's ValueError
    check guards against it everywhere else). The variant is read from reports/v14_selection.csv,
    not re-decided here. Also reports outbreak-week MAE for the same two models; it does not affect
    `passes`, which uses only the pre-registered weather_wins rule (min_gain 0.02,
    min_years_better 3) from configs/config.yaml.
    """
    variant = read_chosen_variant(horizon)
    feature_set = "v3a" if variant == "A" else "v3b"
    fold_transform = add_rain_anomalies if variant == "B" else None

    data = load_training_data(horizon)
    v1_results = cross_validate(data, FEATURE_SETS["v1"])
    chosen_results = cross_validate(data, FEATURE_SETS[feature_set], fold_transform=fold_transform)

    v1_mae = v1_results["model"]
    chosen_mae = chosen_results["model"]
    gain_pct = (1 - chosen_mae.mean() / v1_mae.mean()) * 100
    years_better = int((chosen_mae < v1_mae).sum())
    passes = weather_wins(v1_mae, chosen_mae)

    v1_outbreak = outbreak_mae_by_year(data, FEATURE_SETS["v1"])
    chosen_outbreak = outbreak_mae_by_year(
        data, FEATURE_SETS[feature_set], fold_transform=fold_transform
    )

    return {
        "horizon": horizon,
        "variant": variant,
        "v1": v1_mae,
        "chosen": chosen_mae,
        "gain_pct": gain_pct,
        "years_better": years_better,
        "passes": passes,
        "v1_outbreak": v1_outbreak,
        "chosen_outbreak": chosen_outbreak,
    }


def run_selection() -> None:
    """Compare A and B per horizon on validation years 2016-2020; write reports/v14_selection.csv.

    This is the only path CI runs (ci.yml: `python -m src.weather_followup select`).
    """
    rows = []
    for h in HORIZONS:
        result = select_variant(h)
        logger.info(
            "%d week(s) ahead: A %.4f | B %.4f | chosen %s",
            h,
            result["a_mean"],
            result["b_mean"],
            result["chosen"],
        )
        for variant, label in [("a", "A"), ("b", "B")]:
            row = {"horizon": h, "variant": label}
            for year in VALIDATION_YEARS:
                row[year] = result[variant].loc[year]
            row["mean"] = result[f"{variant}_mean"]
            row["chosen"] = result["chosen"] == label
            rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(SELECTION_CSV, index=False)
    logger.info("Saved reports/v14_selection.csv")


def run_final_test() -> Path:
    """Rerun the one-time final test on 2021-2025, for manual reproduction only.

    The official result is CI run 46284769469 on commit 34da05b (see docs/EXPERIMENT_PLAN.md,
    "Final test record"), already committed to reports/v14_final.csv and v14_outbreak.csv.
    Normal CI never calls this -- ci.yml only runs `select`. Reproductions are written
    to a new temporary directory, never over the committed official results.
    """
    print(
        "WARNING: this is a manual reproduction only, not the official v1.4 final test.\n"
        "The official result is CI run 46284769469 on commit 34da05b "
        "(docs/EXPERIMENT_PLAN.md, 'Final test record'). Do not treat these numbers as official, "
        "and do not overwrite reports/v14_final.csv or v14_outbreak.csv with them.",
        file=sys.stderr,
    )
    final_rows, outbreak_rows = [], []
    for h in HORIZONS:
        result = final_test(h)
        logger.info(
            "%d week(s) ahead, final test (variant %s): gain %.4f%% | years better %d | passes %s",
            h,
            result["variant"],
            result["gain_pct"],
            result["years_better"],
            result["passes"],
        )
        for label, series, outbreak_series in [
            ("v1", result["v1"], result["v1_outbreak"]),
            (result["variant"], result["chosen"], result["chosen_outbreak"]),
        ]:
            row = {"horizon": h, "variant": label}
            for year in FINAL_TEST_YEARS:
                row[year] = series.loc[year]
            row["mean"] = series.mean()
            row["gain_pct"] = result["gain_pct"]
            row["years_better"] = result["years_better"]
            row["passes"] = result["passes"]
            final_rows.append(row)

            orow = {"horizon": h, "variant": label}
            for year in FINAL_TEST_YEARS:
                orow[year] = outbreak_series.loc[year]
            orow["mean"] = outbreak_series.mean()
            outbreak_rows.append(orow)

    output_dir = Path(tempfile.mkdtemp(prefix="dengue-v14-reproduction-"))
    pd.DataFrame(final_rows).to_csv(output_dir / "v14_final.csv", index=False)
    pd.DataFrame(outbreak_rows).to_csv(output_dir / "v14_outbreak.csv", index=False)
    logger.info("Saved unofficial reproduction results to %s", output_dir)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        nargs="?",
        default="select",
        choices=["select", "final"],
        help="'select' (default, used by CI): validation-year comparison only. "
        "'final': manual reproduction of the one-time 2021-2025 test; not for CI.",
    )
    args = parser.parse_args()

    setup_logging()
    if args.command == "select":
        run_selection()
    else:
        run_final_test()
