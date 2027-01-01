"""Tests for provenance recording."""

import hashlib
import subprocess

from src.provenance import CONFIG, build_provenance, code_commit, code_dirty, sha256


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


def test_reports_are_recorded_only_when_the_data_uses_them(tmp_path, monkeypatch):
    weather = tmp_path / "weather.csv"
    weather.write_text("date\n2026-12-20\n")
    table = tmp_path / "ndcu.csv"
    table.write_text("start_date\n2026-12-14\n")
    raw = tmp_path / "raw.csv"
    paths = {"raw_csv": raw, "raw_rda": raw, "ndcu_weekly": table, "weather_daily": weather}
    monkeypatch.setitem(CONFIG, "paths", paths)

    raw.write_text("start_date\n2026-09-07\n")
    assert build_provenance()["data"]["ndcu_csv_sha256"] is None
    raw.write_text("start_date,source\n2026-12-14,ndcu\n")
    assert build_provenance()["data"]["ndcu_csv_sha256"] == sha256(table)
