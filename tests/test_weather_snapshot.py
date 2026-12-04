import hashlib

import pytest

from src import weather_snapshot as ws

CSV = b"district,date,precipitation_sum\nColombo,2026-01-01,1.0\n"


class Reply:
    def __init__(self, content, status=200):
        self.content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"{self.status_code} error")


def test_matching_snapshot_is_saved(tmp_path):
    path = tmp_path / "external" / "weather_daily.csv"
    good = hashlib.sha256(CSV).hexdigest()
    ws.fetch_snapshot("u", good, path, get=lambda url, timeout: Reply(CSV))
    assert path.read_bytes() == CSV


def test_changed_snapshot_is_refused_and_not_saved(tmp_path):
    path = tmp_path / "weather_daily.csv"
    with pytest.raises(ValueError, match="does not match the pinned SHA-256"):
        ws.fetch_snapshot("u", "0" * 64, path, get=lambda url, timeout: Reply(CSV))
    assert not path.exists()


def test_download_error_is_raised(tmp_path):
    with pytest.raises(RuntimeError, match="404"):
        ws.fetch_snapshot(
            "u", "0" * 64, tmp_path / "w.csv", get=lambda url, timeout: Reply(b"", 404)
        )


def test_config_pins_a_github_release_file():
    assert ws.SNAPSHOT["url"].startswith("https://github.com/")
    assert len(ws.SNAPSHOT["sha256"]) == 64
