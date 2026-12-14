"""Jobs that launch the installed MSIX exe stay off Blacksmith Windows runners.

A Blacksmith Windows runner can deny CreateProcess on
C:\\Program Files\\WindowsApps\\...\\Hermes Agent.exe ("Access is denied."), so the x64 MSIX
smoke and the x64 packaged-bundle leg (the Windows signed-package acceptance) fail before the
app runs. Neither may be waived, so the runner class alone could block a release.
"""
from pathlib import Path

import hermes_yaml
import pytest

from tests.ci import _gha_expr as gha

ROOT = Path(__file__).resolve().parents[2]

# (workflow, job, inputs that select each Windows leg)
MSIX_LAUNCH_JOBS = [
    ("desktop-bundle-smoke.yml", "smoke", {"platform": "win32", "arch": "x64"}),
    ("desktop-bundle-smoke.yml", "smoke", {"platform": "win32", "arch": "arm64"}),
    ("install-e2e-windows-bundled.yml", "bundled-e2e", {"bundle-arch": "x64"}),
    ("install-e2e-windows-bundled.yml", "bundled-e2e", {"bundle-arch": "arm64"}),
]


def _runner(workflow: str, job: str, inputs: dict) -> str:
    text = (ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8-sig")
    runs_on = hermes_yaml.safe_load(text)["jobs"][job]["runs-on"]
    return str(gha.render(runs_on, {"inputs": inputs})).strip()


@pytest.mark.parametrize(("workflow", "job", "inputs"), MSIX_LAUNCH_JOBS)
def test_msix_launching_jobs_run_on_github_hosted_windows(workflow, job, inputs):
    runner = _runner(workflow, job, inputs)
    assert not runner.startswith("blacksmith-"), (workflow, job, inputs, runner)
    assert runner.startswith("windows-"), (workflow, job, inputs, runner)
    arch = inputs.get("arch") or inputs["bundle-arch"]
    # Hosted arm64 labels carry "arm"; an x64 leg on one would run the wrong architecture.
    assert ("arm" in runner) == (arch == "arm64"), (workflow, job, inputs, runner)
