"""Tests for provenance recording."""

import hashlib
import subprocess

from src.provenance import build_provenance, code_commit, code_dirty, sha256


def test_sha256_matches_hashlib_and_changes_with_content(tmp_path):
    path = tmp_path / "data.txt"
    path.write_bytes(b"hello")
    assert sha256(path) == hashlib.sha256(b"hello").hexdigest()

    path.write_bytes(b"hellp")
    assert sha256(path) != hashlib.sha256(b"hello").hexdigest()


def test_code_commit_uses_the_env_var_when_set(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    assert code_commit() == "abc123"


def test_code_dirty_true_when_porcelain_output_is_non_empty(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=" M src/train.py\n", stderr="")

    monkeypatch.setattr("src.provenance.subprocess.run", fake_run)
    assert code_dirty() is True


def test_code_dirty_false_when_porcelain_output_is_empty(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr("src.provenance.subprocess.run", fake_run)
    assert code_dirty() is False


def test_code_dirty_false_when_git_is_unavailable(monkeypatch):
    def fake_run(*args, **kwargs):
        raise OSError

    monkeypatch.setattr("src.provenance.subprocess.run", fake_run)
    assert code_dirty() is False


def test_build_provenance_has_the_expected_keys():
    record = build_provenance()
    assert set(record) == {
        "trained_at",
        "code_commit",
        "code_dirty",
        "data",
        "environment",
        "model",
    }
    assert isinstance(record["code_dirty"], bool)
    assert record["data"]["weather_end"] >= record["data"]["weather_start"]
