"""Publishing must never leave the release without a complete table."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from src.publish_tables import TABLES, TRIES, Release, publish, repair, with_suffix

URL = "https://github.com/me/repo/releases/download/the-tag/table.csv"


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class FakeGitHub:
    """A release in memory. `fail_at` makes the n-th command that changes something fail."""

    def __init__(self, files: dict[str, bytes], fail_at=(), cut_upload=False):
        self.files = {number: [name, data] for number, (name, data) in enumerate(files.items())}
        self.fail_at = set(fail_at)
        self.cut_upload = cut_upload
        self.changes = 0

    def contents(self) -> dict[str, bytes]:
        return {name: data for name, data in self.files.values()}

    def __call__(self, *args: str) -> str:
        if args[0] == "api" and "--method" not in args:
            assert args[1] == "repos/me/repo/releases/tags/the-tag"
            assets = [
                {"id": number, "name": name, "digest": sha(data)}
                for number, (name, data) in self.files.items()
            ]
            return json.dumps({"assets": assets})

        self.changes += 1
        if self.changes in self.fail_at:
            raise subprocess.CalledProcessError(1, args)
        if args[:3] == ("release", "upload", "the-tag"):
            path = Path(args[3])
            self.files = {n: f for n, f in self.files.items() if f[0] != path.name}
            data = path.read_bytes()
            self.files[100 + self.changes] = [path.name, data[:1] if self.cut_upload else data]
            return ""
        number = int(next(a for a in args if "/assets/" in a).split("/")[-1])
        if "DELETE" in args:
            del self.files[number]
        else:
            name = args[-1].removeprefix("name=")
            assert name not in self.contents(), "GitHub refuses a name that is already used"
            self.files[number][0] = name
        return ""


def release(github: FakeGitHub) -> Release:
    return Release(URL, run=github, sleep=lambda seconds: None)


@pytest.fixture
def new_table(tmp_path):
    path = tmp_path / "table.csv"
    path.write_bytes(b"new")
    return path


def test_new_table_replaces_the_old_one_and_the_old_one_is_kept(new_table):
    github = FakeGitHub({"table.csv": b"old", "table.previous.csv": b"older"})
    assert publish(release(github), new_table)
    assert github.contents() == {"table.csv": b"new", "table.previous.csv": b"old"}


def test_first_table_of_a_release(new_table):
    github = FakeGitHub({})
    assert publish(release(github), new_table)
    assert github.contents() == {"table.csv": b"new"}


def test_same_table_changes_nothing(new_table):
    github = FakeGitHub({"table.csv": b"new"})
    assert not publish(release(github), new_table)
    assert github.changes == 0


def test_incomplete_upload_keeps_the_old_table(new_table):
    github = FakeGitHub({"table.csv": b"old"}, cut_upload=True)
    with pytest.raises(RuntimeError, match="old table stays"):
        publish(release(github), new_table)
    assert github.contents()["table.csv"] == b"old"


@pytest.mark.parametrize("first_failure", [1, 2, 3, 4])
def test_github_stops_answering_at_any_step(new_table, first_failure):
    """Upload, delete, two renames: whichever fails for good, a complete table is left or the
    next repair brings it back."""
    failures = range(first_failure, first_failure + TRIES)
    github = FakeGitHub({"table.csv": b"old", "table.previous.csv": b"older"}, fail_at=failures)
    with pytest.raises(subprocess.CalledProcessError):
        publish(release(github), new_table)
    repaired = repair(release(github))
    assert repaired == (first_failure == 4)
    assert github.contents()["table.csv"] == (b"new" if repaired else b"old")


def test_one_failed_rename_is_tried_again(new_table):
    github = FakeGitHub({"table.csv": b"old"}, fail_at=[3])
    assert publish(release(github), new_table)
    assert github.contents()["table.csv"] == b"new"


def test_repair_leaves_a_healthy_release_alone():
    """A leftover second file was never checked, so it must not replace the table."""
    github = FakeGitHub({"table.csv": b"old", "table.new.csv": b"ne"})
    assert not repair(release(github))
    assert github.changes == 0


def test_release_and_names_come_from_the_address_the_build_downloads():
    names = {key: Release(url) for key, (url, _) in TABLES.items()}
    assert {r.repo for r in names.values()} == {"Danishiyan/dengue-early-warning"}
    assert (names["ndcu"].tag, names["ndcu"].name) == ("ndcu-weekly", "ndcu_weekly.csv")
    assert (names["weather"].tag, names["weather"].name) == ("weather-daily", "weather_daily.csv")
    assert all(csv.name == names[key].name for key, (_, csv) in TABLES.items())
    assert with_suffix("ndcu_weekly.csv", "previous") == "ndcu_weekly.previous.csv"
