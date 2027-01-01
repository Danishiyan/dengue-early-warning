"""The scheduled workflow must update the same release files that the build downloads."""

import yaml

from src.check_data import READY_TIMEOUT_SECONDS, READY_TRIES
from src.config import PROJECT_ROOT
from src.download_weather import MAX_WAIT_SECONDS
from src.publish_tables import TABLES

WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "data-check.yml"
JOB = yaml.safe_load(WORKFLOW.read_text())["jobs"]["check"]
STEPS = JOB["steps"]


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


def test_run_is_not_cut_off_while_it_waits_for_the_live_service():
    """The longest case: no answer at every try and the longest allowed wait after each one."""
    longest = READY_TRIES * READY_TIMEOUT_SECONDS + (READY_TRIES - 1) * MAX_WAIT_SECONDS
    five_minutes_for_the_other_steps = 5 * 60
    assert JOB["timeout-minutes"] * 60 >= longest + five_minutes_for_the_other_steps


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
