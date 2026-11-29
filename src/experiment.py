"""Log cross-validation results to MLflow so runs can be compared over time.

Run:   python -m src.experiment
View:  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   (then open http://127.0.0.1:5000)
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.features import HORIZONS
from src.log import setup_logging
from src.train import FEATURE_SETS, cross_validate, load_training_data

logger = logging.getLogger(__name__)

MLRUNS_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT = "dengue-next-week-cases"
RULE = load_config()["evaluation"]["weather_rule"]


def log_results(
    results: pd.DataFrame,
    params: dict[str, dict],
    tracking_uri: str,
    artifact_dir: Path,
    version: str = "v1",
    horizon: int = 1,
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
        with mlflow.start_run(run_name=f"h{horizon}-{version}-{method}") as run:
            mlflow.set_tags({"version": version, "method": method, "horizon": str(horizon)})
            mlflow.log_params(params[method])
            for year, value in maes.items():
                mlflow.log_metric(f"mae_{year}", float(value))
            mlflow.log_metric("mae_avg", float(maes.mean()))
            run_ids[method] = run.info.run_id
        logger.info("Logged %s: average MAE %.1f", method, maes.mean())
    return run_ids


def experiment_params(feature_set: str, horizon: int = 1) -> dict[str, dict]:
    """The settings behind each run, read from the config."""
    config = load_config()
    data = {
        "start_year": config["data"]["start_year"],
        "test_years": ",".join(str(y) for y in config["evaluation"]["test_years"]),
        "horizon": horizon,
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


def weather_wins(v1: pd.Series, v2: pd.Series, rule: dict = RULE) -> bool:
    """Pre-registered rule: v2 needs a large enough average gain AND enough winning years."""
    gain = 1 - v2.mean() / v1.mean()
    years_better = int((v2 < v1).sum())
    return gain >= rule["min_gain"] and years_better >= rule["min_years_better"]


def plot_horizons(summary: pd.DataFrame, path: Path) -> None:
    """Average MAE against forecast horizon for the baseline, v1 and v2."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    styles = {
        "baseline": ("Same as this week", "--"),
        "v1": ("v1 case history", "-"),
        "v2": ("v2 + weather", "-"),
    }
    for col, (label, style) in styles.items():
        ax.plot(summary["horizon"], summary[col], style, marker="o", label=label)
    ax.set_xticks(summary["horizon"])
    ax.set_xlabel("Weeks ahead")
    ax.set_ylabel("Average MAE 2021-2025 (cases per area per week)")
    ax.set_title("Forecast error grows with the horizon")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    setup_logging()
    MLRUNS_DIR.mkdir(exist_ok=True)
    store = {
        "tracking_uri": f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}",
        "artifact_dir": MLRUNS_DIR / "artifacts",
    }
    by_year, summary = [], []
    for h in HORIZONS:
        data = load_training_data(h)
        v1 = cross_validate(data, FEATURE_SETS["v1"])
        v2 = cross_validate(data, FEATURE_SETS["v2"])
        log_results(v1, experiment_params("v1", h), **store, version="v1", horizon=h)
        log_results(v2[["model"]], experiment_params("v2", h), **store, version="v2", horizon=h)

        table = pd.DataFrame(
            {"baseline": v1["baseline_last_week"], "v1": v1["model"], "v2": v2["model"]}
        )
        by_year.append(table.assign(horizon=h))
        chosen = "v2" if weather_wins(v1["model"], v2["model"]) else "v1"
        means = table.mean()
        summary.append(
            {
                "horizon": h,
                "baseline": round(means["baseline"], 2),
                "v1": round(means["v1"], 2),
                "v2": round(means["v2"], 2),
                "weather_gain_pct": round((1 - means["v2"] / means["v1"]) * 100, 2),
                "v2_years_better": int((table["v2"] < table["v1"]).sum()),
                "v2_years_better_rounded": int((table["v2"].round(1) < table["v1"].round(1)).sum()),
                "chosen": chosen,
                "beats_baseline": bool(means[chosen] < means["baseline"]),
            }
        )

    reports = PROJECT_ROOT / "reports"
    pd.concat(by_year).round(2).to_csv(reports / "horizons_by_year.csv")
    summary = pd.DataFrame(summary)
    summary.to_csv(reports / "horizons_summary.csv", index=False)
    plot_horizons(summary, reports / "figures" / "11_mae_by_horizon.png")
    logger.info("Results by horizon:\n%s", summary.to_string(index=False))
