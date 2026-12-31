"""Dependency-gated gateway cases run in a job that has their dependency.

The ordinary pytest slices omit the ``messaging`` extra, so a gateway test that probes for the REAL
Discord/Telegram/Slack distribution skips there. Only the e2e job installs that extra; every such
file must be named by its messaging step (and start the e2e lane), or it is never run anywhere.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_platform.resolver import locate_command
from tests.ci import _gha_expr as gha

_REPO = Path(__file__).resolve().parents[2]
_SDK_PROBE = re.compile(r"PathFinder\.find_spec\(\s*[\"'](discord|telegram|slack_bolt|slack_sdk)[\"']\s*\)")


def test_every_messaging_gated_gateway_file_runs_in_the_messaging_job():
    # POSIX form: the workflow and classify_changes name files with "/" on every host.
    gated = sorted(path.relative_to(_REPO).as_posix() for path in (_REPO / "tests" / "gateway").glob("test_*.py")
                   if _SDK_PROBE.search(path.read_text(encoding="utf-8")))
    assert gated, "no messaging-gated gateway file found; the probe pattern drifted"
    yaml = pytest.importorskip("hermes_yaml")
    job = yaml.safe_load((_REPO / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8"))["jobs"]["e2e"]
    extras = next(step["with"]["extras"] for step in job["steps"] if "setup-pm" in step.get("uses", ""))
    assert "messaging" in extras
    script = "\n".join(step.get("run", "") for step in job["steps"] if "messaging-gated" in step.get("name", ""))
    missing = [path for path in gated if path not in script]
    assert not missing, f"never run with their SDK installed: {missing}"
    # A skip in that step is a coverage hole, not a pass.
    assert "-rs" in script and "--fail-on-skip" in script
    spec = importlib.util.spec_from_file_location("classify_changes", _REPO / "scripts" / "ci" / "classify_changes.py")
    classify_changes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(classify_changes)
    assert all(classify_changes.classify([path])["e2e"] for path in gated), "editing one must start the e2e job"


@pytest.mark.platforms("linux")
def test_messaging_blocking_and_observation_use_the_same_files_and_separate_reports(tmp_path):
    yaml = pytest.importorskip("hermes_yaml")
    job = yaml.safe_load((_REPO / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["jobs"]["e2e"]
    blocking = next(s for s in job["steps"] if s.get("name") == "Run messaging-gated gateway cases")
    assert blocking["env"].get("HERMES_TEST_QUARANTINE_MODE") == "exclude"
    observe = next(s for s in job["steps"] if "quarantined messaging" in s.get("name", ""))
    assert observe["continue-on-error"] is True
    ctx = {"runner": {"temp": str(tmp_path)}, "matrix": {"slice": 1},
           "steps": {blocking["id"]: {"outcome": "failure"}}, "__status__": {"cancelled": False}}
    assert gha.condition(observe["if"], ctx)
    assert not gha.condition(observe["if"], {**ctx, "matrix": {"slice": 2}})
    # Record both runner invocations, including the SDK-enabled job's no-skip policy.
    stub = r'''
    python3() { return 0; }
    scripts/run_tests.sh() {
      printf '%s\n' "$@" > "$RUNNER_TEMP/$MODE.args"
    }
    '''
    for mode, step in (("block", blocking), ("observe", observe)):
        env = {"PATH": os.pathsep.join([str(Path(sys.executable).parent), os.defpath]),
               "RUNNER_TEMP": str(tmp_path), "MODE": mode,
               **{k: gha.to_string(gha.render(v, ctx)) for k, v in step["env"].items()}}
        proc = subprocess.run([locate_command("bash").command[0], "-eo", "pipefail", "-c", stub + step["run"]],
                              env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15, check=False)
        assert proc.returncode == 0, proc.stderr
    block, only = [(tmp_path / f"{m}.args").read_text().splitlines() for m in ("block", "observe")]
    assert "--fail-on-skip" in block and "--fail-on-skip" not in only
    assert only[only.index("--quarantine-mode") + 1] == "only"
    files = Path(only[only.index("--files-from") + 1]).read_text().splitlines()
    assert files and files == [p for p in block if p.startswith("tests/gateway/")]
    reports = {gha.render(blocking["env"]["HERMES_TEST_JUNIT_XML"], ctx), only[only.index("--junit-xml") + 1]}
    upload = next(s for s in job["steps"] if s.get("with", {}).get("name", "").startswith("flake-report-"))
    pattern = gha.render(upload["with"]["path"], ctx)
    assert len(reports) == 2 and all(Path(p).match(pattern) for p in reports)
