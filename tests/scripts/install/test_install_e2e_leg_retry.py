"""The install/update E2E leg wrapper retries a failed leg once, from a clean workroot.

Drives tests/install/e2e-assets/leg_retry.py as the workflows do, with a fake phase
driver standing in for windows-e2e.ps1 / macos-desktop-e2e.sh / installer-script-e2e.sh.
The fake's update phase is called "upgrade": the live-system guard refuses any child argv
that pairs a hermes path with an ``update`` word.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[3]
LEG_RETRY = ROOT / "tests" / "install" / "e2e-assets" / "leg_retry.py"

# One phase of a fake leg. It counts its runs, logs into the evidence dir, and fails, passes,
# or classifies a known failure as FAKE_PLAN says for this run of this phase. A first failure
# leaves a process behind, as a crashed install leaves its gateway; its command line names
# nothing of the leg, so only the phase's own process tree identifies it.
DRIVER = r'''
import json, os, subprocess, sys
from pathlib import Path
phase = sys.argv[1]
work, logs = Path(os.environ["FAKE_WORK"]), Path(os.environ["FAKE_LOGS"])
counts = Path(os.environ["FAKE_COUNTS"])
seen = json.loads(counts.read_text()) if counts.exists() else {}
seen[phase] = seen.get(phase, 0) + 1
counts.write_text(json.dumps(seen))
outcome = (json.loads(os.environ["FAKE_PLAN"]).get(phase, []) + ["pass"] * 9)[seen[phase] - 1]
work.mkdir(parents=True, exist_ok=True)
(logs / f"{phase}-{seen[phase]}.log").write_text(outcome)
with open(os.environ["GITHUB_OUTPUT"], "a") as out:
    out.write(f"{phase}_run={seen[phase]}\n")
    if outcome == "known":
        out.write("known_failure=fixture-known\n")
if outcome == "fail" and seen[phase] == 1:
    gateway = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (work / "gateway.pid").write_text(str(gateway.pid))
sys.exit(1 if outcome == "fail" else 0)
'''


def _leg(tmp_path: Path, plan: dict) -> tuple[subprocess.CompletedProcess, dict]:
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    work, logs = tmp_path / "work", tmp_path / "logs"
    logs.mkdir()
    (logs / "recording.mkv").write_text("frames")
    paths = {"work": work, "logs": logs, "output": tmp_path / "output", "summary": tmp_path / "summary",
             "counts": tmp_path / "counts.json"}
    env = {**os.environ, "FAKE_WORK": str(work), "FAKE_LOGS": str(logs), "FAKE_COUNTS": str(paths["counts"]),
           "FAKE_PLAN": json.dumps(plan), "GITHUB_OUTPUT": str(paths["output"]),
           "GITHUB_STEP_SUMMARY": str(paths["summary"])}
    result = subprocess.run(
        [sys.executable, str(LEG_RETRY), "--archive", f"{logs}={logs / 'attempt-1'}",
         "--keep", "recording.mkv", "--phase", "stage", "--phase", "install", "--phase", "upgrade",
         "--phase", "verify-stamp", "--", sys.executable, str(driver), "{phase}"],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    return result, paths


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _flaky_leg_stops_only_its_own_processes(tmp_path: Path):
    # Not the leg's, though its command line names the leg's workroot.
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", str(tmp_path / "work")],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        result, paths = _leg(tmp_path, {"upgrade": ["fail", "pass"]})
        assert result.returncode == 0, result.stdout + result.stderr
        assert not _alive(int((paths["work"] / "gateway.pid").read_text())), \
            "the failed pass's leftover process survived into the retry"
        assert _alive(outsider.pid), "the cleanup killed a process the leg never started"
    finally:
        outsider.kill()
        outsider.wait()
    return result, paths


@pytest.mark.platforms("windows")
def test_a_failed_windows_pass_stops_the_processes_its_phases_started(tmp_path):
    _flaky_leg_stops_only_its_own_processes(tmp_path)


@pytest.mark.platforms("posix")
def test_a_leg_that_fails_once_reruns_every_phase_from_a_clean_workroot_and_is_flagged_flaky(tmp_path):
    result, paths = _flaky_leg_stops_only_its_own_processes(tmp_path)
    counts = json.loads(paths["counts"].read_text())
    # The retry starts over at stage: the phases share state, so nothing is resumed.
    assert counts == {"stage": 2, "install": 2, "upgrade": 2, "verify-stamp": 1}
    # Both passes' evidence ships; the running recording stays where its recorder writes it.
    assert sorted(p.name for p in (paths["logs"] / "attempt-1").iterdir()) == [
        "install-1.log", "stage-1.log", "upgrade-1.log"]
    assert (paths["logs"] / "recording.mkv").exists() and (paths["logs"] / "upgrade-2.log").exists()
    assert "FLAKY" in paths["summary"].read_text() and "::warning title=FLAKY" in result.stdout
    # Only the deciding pass's step outputs reach GITHUB_OUTPUT.
    outputs = paths["output"].read_text().splitlines()
    assert "upgrade_run=2" in outputs and "upgrade_run=1" not in outputs and "flaky=true" in outputs


@pytest.mark.platforms("posix")
def test_a_leg_that_fails_twice_fails_and_a_known_failure_is_never_retried(tmp_path):
    (tmp_path / "red").mkdir()
    red, paths = _leg(tmp_path / "red", {"install": ["fail", "fail"]})
    assert red.returncode == 1
    assert json.loads(paths["counts"].read_text()) == {"stage": 2, "install": 2}
    assert "FLAKY" not in paths["summary"].read_text() and "failed on both attempts" in red.stdout

    (tmp_path / "known").mkdir()
    known, paths = _leg(tmp_path / "known", {"upgrade": ["known"]})
    assert known.returncode == 0
    # One pass only, and the stamp check after a known failure is skipped as before.
    assert json.loads(paths["counts"].read_text()) == {"stage": 1, "install": 1, "upgrade": 1}
    assert "known_failure=fixture-known" in paths["output"].read_text().splitlines()
    assert not (paths["logs"] / "attempt-1").exists()
