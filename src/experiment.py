"""Log cross-validation results to MLflow so runs can be compared over time.

Run:   python -m src.experiment
View:  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   (then open http://127.0.0.1:5000)
"""

import logging
from pathlib import Path

import mlflow
import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.log import setup_logging
from src.train import FEATURE_SETS, cross_validate, load_training_data

logger = logging.getLogger(__name__)

MLRUNS_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT = "dengue-next-week-cases"


def log_results(
    results: pd.DataFrame,
    params: dict[str, dict],
    tracking_uri: str,
    artifact_dir: Path,
    version: str = "v1",
) -> dict[str, str]:
    """Log one MLflow run per method (baseline and model). Returns {method: run_id}.

    `params` maps each method to its own settings, so the baseline run doesn't claim
    model settings it never used.
    """
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(EXPERIMENT)

    run_ids = {}
    for method in results.columns:
        maes = results[method]
        with mlflow.start_run(run_name=f"{version}-{method}") as run:
            mlflow.set_tags({"version": version, "method": method})
            mlflow.log_params(params[method])
            for year, value in maes.items():
                mlflow.log_metric(f"mae_{year}", float(value))
            mlflow.log_metric("mae_avg", float(maes.mean()))
            run_ids[method] = run.info.run_id
        logger.info("Logged %s: average MAE %.1f", method, maes.mean())
    return run_ids


def experiment_params(feature_set: str) -> dict[str, dict]:
    """The settings behind each run, read from the config."""
    config = load_config()
    data = {
        "start_year": config["data"]["start_year"],
        "test_years": ",".join(str(y) for y in config["evaluation"]["test_years"]),
    }
    return {
        "baseline_last_week": {**data, "rule": "next week = this week"},
        "model": {
            **data,
            "model": "HistGradientBoostingRegressor",
            "loss": config["model"]["loss"],
            "random_state": config["model"]["random_state"],
            "max_lag": config["data"]["max_lag"],
            "feature_set": feature_set,
            "n_features": len(FEATURE_SETS[feature_set]),
        },
    }


if __name__ == "__main__":
    setup_logging()
    data = load_training_data()
    v1 = cross_validate(data, FEATURE_SETS["v1"])
    v2 = cross_validate(data, FEATURE_SETS["v2"])

    MLRUNS_DIR.mkdir(exist_ok=True)
    store = {
        "tracking_uri": f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}",
        "artifact_dir": MLRUNS_DIR / "artifacts",
    }
    log_results(v1, experiment_params("v1"), **store, version="v1")
    log_results(v2[["model"]], experiment_params("v2"), **store, version="v2")

    comparison = pd.DataFrame(
        {
            "baseline_last_week": v1["baseline_last_week"],
            "v1_model": v1["model"],
            "v2_model": v2["model"],
        }
    )
    comparison.loc["average"] = comparison.mean()
    comparison = comparison.round(1)
    comparison.to_csv(PROJECT_ROOT / "reports" / "v1_vs_v2.csv")
    logger.info("MAE by test year (lower is better):\n%s", comparison.to_string())
