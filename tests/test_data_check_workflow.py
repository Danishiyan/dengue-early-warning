"""The weekly workflow must update the same release files that the build downloads."""

import yaml

from src.config import PROJECT_ROOT
from src.ndcu_update import TABLE_CSV, TABLE_URL
from src.weather_update import WEATHER, WEATHER_CSV

WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "data-check.yml"
STEPS = yaml.safe_load(WORKFLOW.read_text())["jobs"]["check"]["steps"]


def position(text: str) -> int:
    return next(i for i, step in enumerate(STEPS) if text in step.get("run", ""))


def test_published_files_are_the_ones_the_build_downloads():
    commands = STEPS[position("gh release upload")]["run"].strip().splitlines()
    files = {TABLE_URL: TABLE_CSV, WEATHER["table"]: WEATHER_CSV}
    expected = [
        f"gh release upload {url.split('/')[-2]} {path.relative_to(PROJECT_ROOT)} --clobber"
        for url, path in files.items()
    ]
    assert commands == expected


def test_data_is_checked_before_it_is_published_and_published_before_the_redeploy():
    order = [
        position("src.ndcu_update"),
        position("src.weather_update"),
        position("src.check_data"),
        position("gh release upload"),
        position("RENDER_DEPLOY_HOOK_URL"),
    ]
    assert order == sorted(order)
    check_and_publish = STEPS[order[2]], STEPS[order[3]]
    assert not any("continue-on-error" in step or "if" in step for step in check_and_publish)
