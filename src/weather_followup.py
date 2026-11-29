"""Piece 3 of v1.4: choose variant A or B on validation years 2016-2020 only.

See docs/EXPERIMENT_PLAN.md "v1.4" and its "Selection details" addendum: selection is per
horizon, scored by average MAE over 2016-2020 at full precision, and B wins only if strictly
lower than A (a tie goes to A, the simpler variant). 2021-2025 is reserved for the final test
(piece 4) and must never be touched here -- select_variant asserts every validation year is
before 2021 before running anything.
"""

import logging

import pandas as pd

from src.anomalies import add_rain_anomalies
from src.config import load_config
from src.features import HORIZONS
from src.log import setup_logging
from src.train import FEATURE_SETS, cross_validate, load_training_data

logger = logging.getLogger(__name__)

CONFIG = load_config()
REPORTS_DIR = CONFIG["paths"]["reports"]
VALIDATION_YEARS = [2016, 2017, 2018, 2019, 2020]
FINAL_TEST_YEARS_START = 2021  # piece 4 only; this module must never evaluate these years


def pick_variant(mean_a: float, mean_b: float) -> str:
    """B wins only if strictly lower than A; a tie (or A lower) goes to A, the simpler variant."""
    return "B" if mean_b < mean_a else "A"


def select_variant(horizon: int, validation_years: list[int] = VALIDATION_YEARS) -> dict:
    """Compare v3a and v3b on validation_years; B wins only if strictly lower, else A."""
    assert all(year < FINAL_TEST_YEARS_START for year in validation_years), (
        f"select_variant must only use validation years before {FINAL_TEST_YEARS_START} "
        f"(2021-2025 is reserved for the final test), got {validation_years}"
    )

    data = load_training_data(horizon)
    results_a = cross_validate(data, FEATURE_SETS["v3a"], test_years=validation_years)
    results_b = cross_validate(
        data,
        FEATURE_SETS["v3b"],
        fold_transform=add_rain_anomalies,
        test_years=validation_years,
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


if __name__ == "__main__":
    setup_logging()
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
    summary.to_csv(REPORTS_DIR / "v14_selection.csv", index=False)
    logger.info("Saved reports/v14_selection.csv")
