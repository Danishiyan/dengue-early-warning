"""Simple forecasts that every ML model must beat."""

import logging

import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.features import FEATURES_CSV
from src.log import setup_logging

logger = logging.getLogger(__name__)

CONFIG = load_config()
REPORTS_DIR = CONFIG["paths"]["reports"]
TEST_YEARS = CONFIG["evaluation"]["test_years"]


def add_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Add one prediction column per baseline."""
    df = df.copy()
    by_area = df.groupby("district")["cases"]
    df["pred_last_week"] = df["cases"]
    df["pred_mean_4"] = by_area.transform(lambda s: s.rolling(4).mean())
    df["pred_last_year"] = by_area.shift(51)
    return df


def time_series_folds(df: pd.DataFrame, test_years=TEST_YEARS):
    """Yield (year, train, test): train on earlier years, test on one year.

    Purge: a training row is kept only if its label week (`target_week`) starts before the
    test year. Otherwise the last weeks of the previous year would train on answers that
    lie inside the test year (more weeks for longer horizons).
    """
    for year in test_years:
        test = df[df["year"] == year]
        test_start = test["start_date"].min()
        train = df[(df["year"] < year) & (df["target_week"] < test_start)]
        yield year, train, test


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean absolute error: average size of the mistake, in cases."""
    return (y_true - y_pred).abs().mean()


if __name__ == "__main__":
    setup_logging()
    data = pd.read_csv(FEATURES_CSV, parse_dates=["start_date"])
    data["target_week"] = data["start_date"] + pd.Timedelta(weeks=1)
    data = add_baselines(data)
    data = data[~data["is_recent"]].dropna(subset=["target", "pred_last_year"])

    baselines = ["pred_last_week", "pred_mean_4", "pred_last_year"]
    rows = []
    for year, _train, test in time_series_folds(data):
        row = {"test_year": year}
        for name in baselines:
            row[name] = mae(test["target"], test[name])
        rows.append(row)

    results = pd.DataFrame(rows).set_index("test_year").round(1)
    logger.info("MAE (cases per area per week), lower is better:\n%s", results.to_string())
    logger.info("Average: %s", results.mean().round(1).to_dict())

    results.to_csv(REPORTS_DIR / "baseline_results.csv")

    fig, ax = plt.subplots(figsize=(9, 4))
    results.plot(kind="bar", ax=ax)
    ax.set_title("Baseline error by test year (MAE, lower is better)")
    ax.set_xlabel("Test year")
    ax.set_ylabel("MAE (cases per area per week)")
    ax.legend(["Same as last week", "Mean of last 4 weeks", "Same week last year"])
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "06_baseline_mae.png", dpi=150)
