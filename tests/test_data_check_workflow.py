"""The scheduled workflow must update the same release files that the build downloads."""

import yaml

from src.config import PROJECT_ROOT
from src.publish_tables import TABLES

WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "data-check.yml"
STEPS = yaml.safe_load(WORKFLOW.read_text())["jobs"]["check"]["steps"]


def position(text: str) -> int:
    return next(i for i, step in enumerate(STEPS) if text in step.get("run", ""))


def position_of_command(command: str) -> int:
    return next(i for i, step in enumerate(STEPS) if step.get("run", "").strip() == command)


def test_published_files_are_the_ones_the_build_downloads():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text()
    assert "GH_TOKEN" in STEPS[position_of_command("python -m src.publish_tables")]["env"]
    for url, path in TABLES.values():
        assert f" {url} {path.relative_to(PROJECT_ROOT)}\n" in dockerfile


def test_no_step_deletes_a_table_before_the_new_one_is_uploaded():
    assert not any("--clobber" in step.get("run", "") for step in STEPS)


def test_data_is_checked_before_it_is_published_and_published_before_the_redeploy():
    order = [
        position_of_command("python -m src.publish_tables --repair"),
        position("src.ndcu_update"),
        position("src.weather_update"),
        position("src.check_data"),
        position_of_command("python -m src.publish_tables"),
        position("RENDER_DEPLOY_HOOK_URL"),
    ]
    assert order == sorted(order)
    check_and_publish = STEPS[order[3]], STEPS[order[4]]
    assert not any("continue-on-error" in step or "if" in step for step in check_and_publish)
