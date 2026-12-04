"""Fetch the pinned weather snapshot used by every build.

The snapshot is a copy of the Open-Meteo archive data (licence CC BY 4.0) saved by
`python -m src.download_weather` and published once as a GitHub release asset.
Builds (Docker image, CI) download that fixed file instead of calling Open-Meteo:
the free API's quota made deploys fail with HTTP 429 (4 Dec 2026), and a fixed file
also makes every build use exactly the same weather input.

The file's SHA-256 is pinned in configs/config.yaml, so a changed or damaged file is
refused instead of silently changing the model's inputs.
To refresh the weather: run `python -m src.download_weather`, publish the new CSV as a
new release asset, then update `weather.snapshot` (url + sha256) in the config.
"""

import hashlib
import logging
from pathlib import Path

import requests

from src.config import load_config
from src.log import setup_logging

logger = logging.getLogger(__name__)

CONFIG = load_config()
SNAPSHOT = CONFIG["weather"]["snapshot"]
WEATHER_CSV = CONFIG["paths"]["weather_daily"]


def fetch_snapshot(
    url: str, expected_sha256: str, path: Path = WEATHER_CSV, get=requests.get
) -> Path:
    """Download the snapshot, check its SHA-256, then save it. Nothing is saved on a mismatch."""
    logger.info("Downloading weather snapshot %s", url)
    response = get(url, timeout=120)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"Weather snapshot does not match the pinned SHA-256: "
            f"expected {expected_sha256}, got {digest}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    logger.info("Saved %s (%d bytes, sha256 %s…)", path.name, len(response.content), digest[:12])
    return path


if __name__ == "__main__":
    setup_logging()
    fetch_snapshot(SNAPSHOT["url"], SNAPSHOT["sha256"])
