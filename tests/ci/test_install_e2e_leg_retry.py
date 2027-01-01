"""Every source install/update E2E leg runs its driver through the one in-job retry.

A leg that calls its driver directly would turn a one-off runner flake red for the whole
Stable Release run, and GitHub reruns a failed job only once every other job has finished.
The packaged-bundle arms are not source legs and keep their own steps.
"""
from __future__ import annotations

import re
from pathlib import Path

import hermes_yaml
import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
DRIVERS = ("windows-e2e.ps1", "installer-script-e2e.sh", "macos-desktop-e2e.sh")


@pytest.mark.parametrize("workflow", ["install-e2e-run.yml", "install-e2e-windows-run.yml",
                                      "install-e2e-macos-run.yml"])
def test_each_source_leg_driver_step_goes_through_the_leg_retry(workflow):
    jobs = hermes_yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"]
    driven = [(name, step) for name, job in jobs.items() for step in job.get("steps", [])
              if any(driver in step.get("run", "") for driver in DRIVERS)]
    assert driven, workflow
    for name, step in driven:
        assert "e2e-assets/leg_retry.py" in step["run"].replace("\\", "/"), (workflow, name, step.get("name"))


# Room the job keeps around the leg step: checkout and setup on a restored tools cache (1-2 min
# in release runs), the recording and evidence upload after it.
_AROUND_THE_LEG_MINUTES = 8


@pytest.mark.parametrize("workflow", ["install-e2e-run.yml", "install-e2e-windows-run.yml",
                                      "install-e2e-macos-run.yml"])
def test_a_leg_ends_on_its_own_clock_before_the_job_timeout_cancels_it(workflow):
    """A hung or retried leg must fail with its own reason, never as GitHub's 'cancelled'."""
    document = hermes_yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    triggers = document.get("on", document.get(True))
    job_minutes = triggers["workflow_call"]["inputs"]["timeout-minutes"]["default"]
    runs = [step["run"] for job in document["jobs"].values() for step in job.get("steps", [])
            if re.search(r"e2e-assets[\\\\/]leg_retry\.py", step.get("run", ""))]
    assert runs, workflow
    for run in runs:
        pass_timeout = re.search(r"--pass-timeout (\d+)", run)
        budget = re.search(r"--budget (\d+)", run)
        assert pass_timeout and budget, (workflow, "the leg retry runs without its own clock")
        assert int(pass_timeout.group(1)) <= int(budget.group(1))
        assert int(budget.group(1)) / 60 + _AROUND_THE_LEG_MINUTES <= job_minutes, workflow
