"""The Docker build must fetch the same data files as the pipeline."""

from pathlib import Path

from src.config import PROJECT_ROOT
from src.download_data import RAW_URL, RDA_PATH
from src.ndcu_update import TABLE_CSV, TABLE_URL
from src.weather_update import WEATHER, WEATHER_CSV

DOCKERFILE = Path(__file__).parent.parent / "Dockerfile"


def test_dockerfile_adds_the_pipelines_data_files():
    """Each file must land where the next step looks for it, or that step would download it
    inside a cached RUN and could keep old data."""
    added = [line for line in DOCKERFILE.read_text().splitlines() if line.startswith("ADD ")]
    files = {RAW_URL: RDA_PATH, TABLE_URL: TABLE_CSV, WEATHER["table"]: WEATHER_CSV}
    expected = [[url, str(path.relative_to(PROJECT_ROOT))] for url, path in files.items()]
    assert [line.split()[-2:] for line in added] == expected
