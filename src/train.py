"""Train a gradient boosting model and compare it with the best baseline."""

import logging
from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.anomalies import RAIN_ANOMALY_FEATURES, add_rain_anomalies
from src.baselines import REPORTS_DIR, mae, time_series_folds
from src.config import PROJECT_ROOT, load_config
from src.features import FEATURES_CSV, HORIZONS, LAGS, WEATHER_BLOCK_FEATURES, WEATHER_FEATURES
from src.log import setup_logging
from src.provenance import save_provenance

logger = logging.getLogger(__name__)

CONFIG = load_config()
MODELS_DIR = CONFIG["paths"]["models_dir"]
# v1 = case history only; v2 = v1 + weather. Compared with the same CV in src.experiment.
FEATURE_SETS = {
    "v1": [
        "cases",
        *[f"lag_{k}" for k in LAGS],
        "rolling_mean_4",
        "week_sin",
        "week_cos",
        "district",
    ],
}
FEATURE_SETS["v2"] = [*FEATURE_SETS["v1"], *WEATHER_FEATURES]
# v1.4 variant A (docs/EXPERIMENT_PLAN.md): not trained or evaluated until selection (piece 3).
FEATURE_SETS["v3a"] = [*FEATURE_SETS["v1"], *WEATHER_BLOCK_FEATURES]
# v1.4 variant B: v3a + rain anomalies. Not wired into evaluate.py, experiment.py, the API or
# model.serve yet. Any future use outside cross_validate's fold_transform must apply
# add_rain_anomalies the same way (fold-aware, training years only).
FEATURE_SETS["v3b"] = [*FEATURE_SETS["v3a"], *RAIN_ANOMALY_FEATURES]
FOLD_TRANSFORMS = {"v3b": add_rain_anomalies}
SERVE = {int(h): name for h, name in CONFIG["model"]["serve"].items()}  # horizon -> feature set
FEATURES = FEATURE_SETS[SERVE[1]]  # 1-week set (used by evaluate.py and the CV defaults)


def model_path(horizon: int) -> Path:
    """One saved model per forecast horizon."""
    return MODELS_DIR / f"model_h{horizon}.joblib"


def load_training_data(horizon: int = 1) -> pd.DataFrame:
    """Rows we can learn from for one forecast horizon.

    `target` becomes cases `horizon` weeks later. A row is kept only if that target
    week is fully reported, so no label comes from a week that is still arriving.
    `target_week` is the label's actual reporting date, so the CV folds can drop
    training rows whose label falls inside the test year even when a reporting
    week is not exactly 7 days.
    """
    target_week = f"target_h{horizon}_week"
    df = pd.read_csv(FEATURES_CSV, parse_dates=["start_date", target_week])
    target = f"target_h{horizon}"
    df = df[df[f"{target}_reported"] & df[target].notna()].copy()
    df["target"] = df[target]
    df["target_week"] = df[target_week]
    df["seasonal_naive"] = df[f"seasonal_naive_h{horizon}"]
    df["district"] = df["district"].astype("category")
    return df


def make_model() -> HistGradientBoostingRegressor:
    """Gradient boosting that optimises absolute error (the metric we report).

    Early stopping off: a fixed number of trees keeps results from depending on which
    random validation split happened to end training.
    """
    return HistGradientBoostingRegressor(
        loss=CONFIG["model"]["loss"],
        categorical_features="from_dtype",
        random_state=CONFIG["model"]["random_state"],
        early_stopping=CONFIG["model"]["early_stopping"],
        max_iter=CONFIG["model"]["max_iter"],
    )


def cross_validate(
    df: pd.DataFrame,
    features: list[str] = FEATURES,
    fold_transform: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]
    | None = None,
    test_years: list[int] | None = None,
) -> pd.DataFrame:
    """Train on earlier years, test on each year, for the given feature set.

    Compare with 'same as last week'. fold_transform, if given, is applied to (train, test)
    inside each fold, after the split and before fitting (e.g. add_rain_anomalies, which must
    only ever see each fold's own training years). test_years, if given, overrides the default
    test years (e.g. v1.4's 2016-2020 validation years). Both default to None, keeping every
    existing result identical to before these parameters existed.
    """
    rows = []
    folds = time_series_folds(df) if test_years is None else time_series_folds(df, test_years)
    for year, train, test in folds:
        if fold_transform is not None:
            train, test = fold_transform(train, test)
        model = make_model().fit(train[features], train["target"])
        rows.append(
            {
                "test_year": year,
                "baseline_last_week": mae(test["target"], test["cases"]),
                "model": mae(test["target"], model.predict(test[features])),
            }
        )
    return pd.DataFrame(rows).set_index("test_year")


if __name__ == "__main__":
    setup_logging()
    for h in HORIZONS:
        features = FEATURE_SETS[SERVE[h]]
        data = load_training_data(h)
        results = cross_validate(data, features)
        avg = results.mean()
        gain = (1 - avg["model"] / avg["baseline_last_week"]) * 100
        logger.info(
            "%d week(s) ahead, %s features: baseline %.1f | model %.1f | %.1f%% lower",
            h,
            SERVE[h],
            avg["baseline_last_week"],
            avg["model"],
            gain,
        )
        if h == 1:
            logger.info(
                "MAE (cases per area per week), lower is better:\n%s",
                results.round(1).to_string(),
            )
            results.round(1).to_csv(REPORTS_DIR / "model_results.csv")

        final_model = make_model().fit(data[features], data["target"])
        path = model_path(h)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, path)
        logger.info("Saved %s", path.relative_to(PROJECT_ROOT))

    record = save_provenance(MODELS_DIR / "provenance.json")
    save_provenance(REPORTS_DIR / "provenance.json")
    logger.info(
        "Saved provenance: commit %s, dengue data %s",
        record["code_commit"][:12],
        record["data"]["dengue_rda_sha256"][:12],
    )
