"""Log cross-validation results to MLflow so runs can be compared over time.

Run:   python -m src.experiment
View:  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   (then open http://127.0.0.1:5000)
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from src.baselines import mae, time_series_folds
from src.config import PROJECT_ROOT, load_config
from src.features import HORIZONS
from src.log import setup_logging
from src.train import (
    FEATURE_SETS,
    FOLD_TRANSFORMS,
    SERVE,
    cross_validate,
    load_training_data,
    make_model,
)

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


def baseline_mae_by_year(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Per-fold MAE for persistence, rolling level and seasonal naive, aligned with the CV folds.

    seasonal_naive has no value for rows less than 52 weeks into an area's history, so those
    rows are skipped only for that baseline (the other two use every row in the fold).
    """
    rows = []
    for year, _train, test in time_series_folds(data):
        row = {"test_year": year}
        row["persistence"] = mae(test["target"], test["cases"])
        row["rolling_level"] = mae(test["target"], test["rolling_level_4"])
        valid = test.dropna(subset=["seasonal_naive"])
        skipped = len(test) - len(valid)
        if skipped:
            logger.info(
                "%d week(s) ahead, test year %d: skipped %d row(s) with no seasonal_naive baseline",
                horizon,
                year,
                skipped,
            )
        row["seasonal_naive"] = mae(valid["target"], valid["seasonal_naive"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("test_year")


def macro_mae(test: pd.DataFrame, pred_col: str) -> float:
    """MAE averaged over areas: each of the 26 areas counts once, regardless of row count."""
    errors = (test["target"] - test[pred_col]).abs()
    per_area = errors.groupby(test["district"], observed=True).mean()
    return float(per_area.mean())


def outbreak_threshold(train: pd.DataFrame) -> pd.Series:
    """Per-area 90th percentile of the target, using training rows only."""
    return train.groupby("district", observed=True)["target"].quantile(0.9)


def extra_metrics_by_year(data: pd.DataFrame, features: list[str], horizon: int) -> pd.DataFrame:
    """Macro-MAE and outbreak-week MAE for the served model and persistence, per test year.

    An outbreak week is a test row whose target is above that area's 90th percentile target
    in the fold's training rows, so the threshold never sees test-year data.
    """
    rows = []
    for year, train, test in time_series_folds(data):
        model = make_model().fit(train[features], train["target"])
        test = test.copy()
        test["_pred"] = model.predict(test[features])

        threshold = outbreak_threshold(train)
        outbreak = test["target"] > test["district"].map(threshold)
        outbreak_test = test[outbreak]

        rows.append(
            {
                "test_year": year,
                "horizon": horizon,
                "macro_model": macro_mae(test, "_pred"),
                "macro_persistence": macro_mae(test, "cases"),
                "outbreak_weeks": int(outbreak.sum()),
                "outbreak_mae_model": mae(outbreak_test["target"], outbreak_test["_pred"]),
                "outbreak_mae_persistence": mae(outbreak_test["target"], outbreak_test["cases"]),
            }
        )
    return pd.DataFrame(rows).set_index("test_year")


def pick_best_baseline(means: pd.Series) -> tuple[str, float]:
    """The naive baseline (persistence, rolling_level or seasonal_naive) with the lowest MAE."""
    candidates = means[["persistence", "rolling_level", "seasonal_naive"]]
    name = candidates.idxmin()
    return name, candidates[name]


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


def score_horizon(h: int, store: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Cross-validate one horizon and score what is actually served (configs/config.yaml
    model.serve), not just v1 vs v2: at some horizons that is a v1.4 variant (e.g. v3a), never v2.

    Returns (by-year table, summary row, extra by-year metrics), each tagged with `horizon`.
    """
    data = load_training_data(h)
    v1 = cross_validate(data, FEATURE_SETS["v1"])
    v2 = cross_validate(data, FEATURE_SETS["v2"])
    log_results(v1, experiment_params("v1", h), **store, version="v1", horizon=h)
    log_results(v2[["model"]], experiment_params("v2", h), **store, version="v2", horizon=h)

    baselines = baseline_mae_by_year(data, h)
    table = pd.DataFrame(
        {
            "baseline": baselines["persistence"],  # kept for continuity; same as persistence
            "persistence": baselines["persistence"],
            "rolling_level": baselines["rolling_level"],
            "seasonal_naive": baselines["seasonal_naive"],
            "v1": v1["model"],
            "v2": v2["model"],
        }
    )

    served_name = SERVE[h]
    if served_name not in ("v1", "v2"):
        served_cv = cross_validate(
            data, FEATURE_SETS[served_name], fold_transform=FOLD_TRANSFORMS.get(served_name)
        )
        table[served_name] = served_cv["model"]
        log_results(
            served_cv[["model"]],
            experiment_params(served_name, h),
            **store,
            version=served_name,
            horizon=h,
        )

    chosen = "v2" if weather_wins(v1["model"], v2["model"]) else "v1"
    means = table.mean()
    served_mae = means[served_name]
    best_baseline, best_baseline_mae = pick_best_baseline(means)
    lead_vs_best_pct = (1 - served_mae / best_baseline_mae) * 100

    extra = extra_metrics_by_year(data, FEATURE_SETS[served_name], h)
    extra_means = extra.mean()
    outbreak_lead_pct = (
        1 - extra_means["outbreak_mae_model"] / extra_means["outbreak_mae_persistence"]
    ) * 100

    summary_row = {
        "horizon": h,
        "baseline": round(means["baseline"], 2),
        "v1": round(means["v1"], 2),
        "v2": round(means["v2"], 2),
        "weather_gain_pct": round((1 - means["v2"] / means["v1"]) * 100, 2),
        "v2_years_better": int((table["v2"] < table["v1"]).sum()),
        "v2_years_better_rounded": int((table["v2"].round(1) < table["v1"].round(1)).sum()),
        "chosen": chosen,
        "served": served_name,
        "beats_baseline": bool(served_mae < means["baseline"]),
        "persistence": means["persistence"],
        "rolling_level": means["rolling_level"],
        "seasonal_naive": means["seasonal_naive"],
        "best_baseline": best_baseline,
        "best_baseline_mae": best_baseline_mae,
        "lead_vs_best_pct": lead_vs_best_pct,
        "beats_best_baseline": bool(served_mae < best_baseline_mae),
        "macro_model": extra_means["macro_model"],
        "macro_persistence": extra_means["macro_persistence"],
        "outbreak_mae_model": extra_means["outbreak_mae_model"],
        "outbreak_mae_persistence": extra_means["outbreak_mae_persistence"],
        "outbreak_lead_pct": outbreak_lead_pct,
    }
    return table.assign(horizon=h), summary_row, extra.assign(horizon=h)


if __name__ == "__main__":
    setup_logging()
    MLRUNS_DIR.mkdir(exist_ok=True)
    store = {
        "tracking_uri": f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}",
        "artifact_dir": MLRUNS_DIR / "artifacts",
    }
    by_year, extra_by_year, summary = [], [], []
    for h in HORIZONS:
        table, summary_row, extra = score_horizon(h, store)
        by_year.append(table)
        extra_by_year.append(extra)
        summary.append(summary_row)

    reports = PROJECT_ROOT / "reports"
    pd.concat(by_year).round(2).to_csv(reports / "horizons_by_year.csv")
    pd.concat(extra_by_year).round(2).to_csv(reports / "horizons_extra_by_year.csv")
    summary = pd.DataFrame(summary)
    summary.to_csv(reports / "horizons_summary.csv", index=False)
    plot_horizons(summary, reports / "figures" / "11_mae_by_horizon.png")
    logger.info("Results by horizon:\n%s", summary.to_string(index=False))
