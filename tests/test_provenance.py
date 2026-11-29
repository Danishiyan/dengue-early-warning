"""Tests for provenance recording."""

import hashlib

from src.provenance import build_provenance, code_commit, sha256


def test_sha256_matches_hashlib_and_changes_with_content(tmp_path):
    path = tmp_path / "data.txt"
    path.write_bytes(b"hello")
    assert sha256(path) == hashlib.sha256(b"hello").hexdigest()

    path.write_bytes(b"hellp")
    assert sha256(path) != hashlib.sha256(b"hello").hexdigest()


def test_code_commit_uses_the_env_var_when_set(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    assert code_commit() == "abc123"


def test_build_provenance_has_the_expected_keys():
    record = build_provenance()
    assert set(record) == {"trained_at", "code_commit", "data", "environment", "model"}
    assert record["data"]["weather_end"] >= record["data"]["weather_start"]
