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


def _finish(home: Path, finished_at: str, stamp: dict | None = None) -> Path:
    receipt = home / "logs" / "update_receipts" / "latest.json"
    record = json.loads(receipt.read_text(encoding="utf-8"))
    receipt.write_text(json.dumps({**record, "finished_at": finished_at}), encoding="utf-8")
    if stamp is not None:
        (home / "hermes-agent").mkdir(exist_ok=True)
        (home / "hermes-agent" / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")
    return home


def test_a_build_a_later_launch_finished_prints_nothing(tmp_path):
    # The next launch ran the owed tail and wrote a fresh stamp; the receipt still says failed.
    home = _home(tmp_path, ["failed"], [{"step": "build", "reason": "node build exited 1"}])
    _finish(home, "2026-12-03T18:00:00+00:00", {"builtAt": "2026-12-03T17:00:00+00:00"})
    assert "owed" in _run(home)  # the install's own, older stamp
    _finish(home, "2026-12-03T18:00:00+00:00", {"builtAt": "2026-12-03T18:05:00+00:00", "adoptedAt": "x"})
    assert "owed" in _run(home)  # an adoption builds nothing
    _finish(home, "2026-12-03T18:00:00+00:00", {"builtAt": "2026-12-03T18:05:00+00:00"})
    assert _run(home) == ""


def test_only_a_failed_build_stage_and_its_own_follow_ups_count(tmp_path):
    assert _run(_home(tmp_path / "a", [], [{"step": "build", "reason": "x"}])) == ""
    out = _run(_home(tmp_path / "b", ["failed"], [{"step": "gateway_restart", "reason": "unit still old"}]))
    assert "the build stage failed" in out and "gateway_restart" not in out


def test_a_failed_dependency_sync_owes_the_build_too(tmp_path):
    # update_completion._settle_after_commit: `deps` failed and a `dependencies` follow-up, no build stage.
    home = _home(tmp_path, [], [{"step": "dependencies", "reason": "uv download: HTTP Error 618: jwt:expired"}])
    receipt = home / "logs" / "update_receipts" / "latest.json"
    record = json.loads(receipt.read_text(encoding="utf-8"))
    receipt.write_text(json.dumps({**record, "stages": record["stages"] + [{"name": "deps", "outcome": "failed"}]}),
                       encoding="utf-8")
    out = _run(home)
    assert "owed -- update u1: dependencies: uv download: HTTP Error 618" in out and EXPIRED in out
