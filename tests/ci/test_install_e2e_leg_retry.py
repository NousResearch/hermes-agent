"""Every source install/update E2E leg runs its driver through the one in-job retry.

A leg that calls its driver directly would turn a one-off runner flake red for the whole
Stable Release run, and GitHub reruns a failed job only once every other job has finished.
The packaged-bundle arms are not source legs and keep their own steps.
"""
from __future__ import annotations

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
