"""The Docker build must fetch the same data file as the pipeline."""

from pathlib import Path

from src.download_data import RAW_URL, RDA_PATH

DOCKERFILE = Path(__file__).parent.parent / "Dockerfile"


def test_dockerfile_adds_the_pipelines_data_file():
    added = [line for line in DOCKERFILE.read_text().splitlines() if line.startswith("ADD ")]
    assert len(added) == 1
    assert added[0].split()[-2:] == [RAW_URL, "data/raw/"]
    assert RAW_URL.endswith(RDA_PATH.name)  # download_data then finds the file and skips it
