"""tests/install/e2e-assets/owed-build.py: a failing install leg prints the update handoff log
only when the update owes the desktop build.

The log also keeps the faults of update attempts that went on to succeed; printed after an
unrelated failure, they would read as a network fault and earn the leg a needless rerun.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OWED_BUILD = ROOT / "tests" / "install" / "e2e-assets" / "owed-build.py"
EXPIRED = "HTTPError: Response code 618 (jwt:expired) for https://release-assets.githubusercontent.com/kit.zip"


def _home(tmp_path: Path, build_stages: list[str], followups: list[dict]) -> Path:
    logs = tmp_path / "logs"
    (logs / "update_receipts").mkdir(parents=True)
    stages = [{"name": "checkout", "outcome": "ok"}] + [{"name": "build", "outcome": o} for o in build_stages]
    (logs / "update_receipts" / "latest.json").write_text(
        json.dumps({"update_id": "u1", "stages": stages, "followups": followups}), encoding="utf-8")
    lines = [f"handoff line {n}" for n in range(300)] + [EXPIRED, "desktop app build exited 1"]
    (logs / "desktop-update-handoff.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def _run(home: Path) -> str:
    result = subprocess.run([sys.executable, "-B", str(OWED_BUILD), str(home)],
                            capture_output=True, text=True, check=True)
    return result.stdout


def test_an_owed_build_prints_its_follow_up_and_the_end_of_the_handoff_log(tmp_path):
    out = _run(_home(tmp_path, ["failed"], [{"step": "build", "reason": "desktop app build: x" * 200}]))
    assert "the desktop build is owed -- update u1: build: desktop app build: x" in out
    assert EXPIRED in out and "desktop app build exited 1" in out
    # Only the end of the log: the start of a long transcript is not where the error is.
    assert "handoff line 151" not in out and "handoff line 299" in out
    # The follow-up reason is cut, not the whole 4000-character command line.
    assert max(len(line) for line in out.splitlines()) < 400


def test_an_update_that_recovered_prints_nothing_even_with_a_fault_in_the_log(tmp_path):
    # The first build attempt failed, the retry built: the 618 in the log is history.
    assert _run(_home(tmp_path, ["failed", "ok"], [])) == ""


def test_a_home_with_no_receipt_prints_nothing(tmp_path):
    assert _run(tmp_path) == ""
