"""Publish the two data tables as GitHub release files without ever losing one.

`gh release upload --clobber` deletes the old file before it uploads the new one. If the upload
fails in between, the table is gone and neither the build nor the next data check can run.
Here the new file is uploaded under a second name first. Only when GitHub reports the right
checksum for it, the two files swap names. The old table stays as `<name>.previous.csv`.

    python -m src.publish_tables            # both tables (the scheduled data check)
    python -m src.publish_tables ndcu       # only one, after adding reports by hand
    python -m src.publish_tables --repair   # finish a swap that was interrupted
"""

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from src.log import setup_logging
from src.ndcu_update import TABLE_CSV, TABLE_URL
from src.weather_update import WEATHER, WEATHER_CSV

logger = logging.getLogger(__name__)

TABLES = {"ndcu": (TABLE_URL, TABLE_CSV), "weather": (WEATHER["table"], WEATHER_CSV)}
TRIES = 3
WAIT_SECONDS = 5


def gh(*args: str) -> str:
    """Run the GitHub command line tool. A failed command raises CalledProcessError."""
    return subprocess.run(["gh", *args], check=True, stdout=subprocess.PIPE, text=True).stdout


def with_suffix(name: str, word: str) -> str:
    """ndcu_weekly.csv -> ndcu_weekly.new.csv"""
    path = Path(name)
    return f"{path.stem}.{word}{path.suffix}"


class Release:
    """The release that holds one table, found from the address the build downloads."""

    def __init__(self, url: str, run=gh, sleep=time.sleep):
        # https://github.com/<owner>/<repo>/releases/download/<tag>/<name>
        owner, repo, _, _, self.tag, self.name = url.split("/")[-6:]
        self.repo = f"{owner}/{repo}"
        self.new = with_suffix(self.name, "new")
        self.previous = with_suffix(self.name, "previous")
        self.run = run
        self.sleep = sleep

    def files(self) -> dict[str, dict]:
        """The files in the release by name."""
        release = json.loads(self.run("api", f"repos/{self.repo}/releases/tags/{self.tag}"))
        return {file["name"]: file for file in release["assets"]}

    def upload_new(self, path: Path) -> None:
        """Upload under the second name. The published table isn't touched."""
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / self.new
            shutil.copy(path, copy)
            self.run(
                *("release", "upload", self.tag, str(copy), "--clobber", "--repo", self.repo),
            )

    def rename(self, file: dict, name: str) -> None:
        """Rename a file. Tried a few times, because a stop here would leave no table."""
        for attempt in range(1, TRIES + 1):
            try:
                self.run(
                    *("api", "--method", "PATCH", "--silent"),
                    *(f"repos/{self.repo}/releases/assets/{file['id']}", "-f", f"name={name}"),
                )
                return
            except subprocess.CalledProcessError:
                if attempt == TRIES:
                    raise
                self.sleep(WAIT_SECONDS)

    def delete(self, file: dict) -> None:
        address = f"repos/{self.repo}/releases/assets/{file['id']}"
        self.run("api", "--method", "DELETE", "--silent", address)


def publish(release: Release, path: Path) -> bool:
    """Replace the published table by `path`. Returns False if it is the same file already."""
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    files = release.files()
    if files.get(release.name, {}).get("digest") == digest:
        logger.info("%s: unchanged, nothing to publish", release.name)
        return False

    release.upload_new(path)
    files = release.files()
    if files.get(release.new, {}).get("digest") != digest:
        raise RuntimeError(f"{release.new} didn't arrive complete, the old table stays")

    if release.name in files:
        if release.previous in files:
            release.delete(files[release.previous])
        release.rename(files[release.name], release.previous)
    release.rename(files[release.new], release.name)

    if release.files().get(release.name, {}).get("digest") != digest:
        raise RuntimeError(f"{release.name} isn't the new table after the swap")
    logger.info("%s: published (%s)", release.name, digest)
    return True


def repair(release: Release) -> bool:
    """Finish a swap that stopped halfway. Returns True if there was something to do.

    The table can only be missing after its replacement was checked, so that file is complete.
    """
    files = release.files()
    if release.name in files or release.new not in files:
        return False
    release.rename(files[release.new], release.name)
    logger.warning("%s was missing, finished the interrupted swap", release.name)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish the data tables in the GitHub releases.")
    parser.add_argument(
        "tables", nargs="*", metavar="table", help="ndcu or weather (default: both)"
    )
    parser.add_argument("--repair", action="store_true", help="finish an interrupted swap")
    args = parser.parse_args()
    setup_logging()
    unknown = set(args.tables) - set(TABLES)
    if unknown:
        parser.error(f"unknown table: {', '.join(sorted(unknown))}")
    for table in args.tables or TABLES:
        url, csv = TABLES[table]
        if args.repair:
            repair(Release(url))
        else:
            publish(Release(url), csv)
