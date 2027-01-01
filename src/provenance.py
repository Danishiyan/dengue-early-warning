"""Record which data, code and environment produced the trained models."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn

from src.config import PROJECT_ROOT, load_config

CONFIG = load_config()


def sha256(path: Path) -> str:
    """Fingerprint of a file: any change to the file changes this value."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_commit() -> str:
    """Git commit of the code: GIT_COMMIT env var, else git, else 'unknown' (e.g. inside Docker)."""
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_dirty() -> bool:
    """Whether the working tree has uncommitted changes (False if git is unavailable)."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return False


def build_provenance() -> dict:
    paths = CONFIG["paths"]
    dengue = pd.read_csv(paths["raw_csv"], parse_dates=["start_date"])
    uses_reports = "source" in dengue.columns  # set by src.combine_data
    weather = pd.read_csv(paths["weather_daily"], usecols=["date"], parse_dates=["date"])
    return {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
        "data": {
            "dengue_rda_sha256": sha256(paths["raw_rda"]),
            "ndcu_csv_sha256": sha256(paths["ndcu_weekly"]) if uses_reports else None,
            "weather_csv_sha256": sha256(paths["weather_daily"]),
            "dengue_last_week": dengue["start_date"].max().date().isoformat(),
            "weather_start": weather["date"].min().date().isoformat(),
            "weather_end": weather["date"].max().date().isoformat(),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()}-{platform.machine()}",
            "scikit_learn": sklearn.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "not set"),
        },
        "model": {
            "loss": CONFIG["model"]["loss"],
            "early_stopping": CONFIG["model"]["early_stopping"],
            "max_iter": CONFIG["model"]["max_iter"],
            "serve": {str(h): s for h, s in CONFIG["model"]["serve"].items()},
        },
    }


def save_provenance(path: Path) -> dict:
    record = build_provenance()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
