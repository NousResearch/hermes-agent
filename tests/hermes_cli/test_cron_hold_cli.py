"""``hermes cron hold`` / ``hold-status`` / ``resume-hold`` over the real parser, the real
execution ledger and the real run-side gate (``cron.run_hold.ToolBoundaryHold``)."""

import argparse
import json
import threading
import time
from types import SimpleNamespace

import pytest

from hermes_cli.cron import cron_command
from hermes_cli.subcommands.cron import build_cron_parser


@pytest.fixture(autouse=True)
def _isolated_markers(monkeypatch, tmp_path):
    from cron import cancellation, run_hold

    monkeypatch.setattr(cancellation, "_cancels_dir", lambda: tmp_path / "cancels")
    monkeypatch.setattr(run_hold, "_holds_dir", lambda: tmp_path / "holds")


def _cli(capsys, *argv):
    parser = argparse.ArgumentParser(prog="hermes")
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)
    rc = cron_command(parser.parse_args(["cron", *argv]))
    out = capsys.readouterr().out
    return rc, (json.loads(out) if "--json" in argv else out)


def _running_attempt(job_id):
    from cron.executions import create_execution, mark_execution_running

    record = create_execution(job_id, source="test")
    mark_execution_running(record["id"])
    stamp = time.time()
    assert _wait(lambda: time.time() > stamp + 0.01)  # distinct claimed_at: "newest" is unambiguous
    return record["id"]


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_hold_targets_newest_owned_attempt_reads_pending_and_resumes_once(capsys):
    from cron.jobs import create_job, get_job
    from cron.run_hold import ToolBoundaryHold, hold_status

    job = create_job("check the feed", "every 2h", name="hold-me")
    older = _running_attempt(job["id"])
    newest = _running_attempt(job["id"])
    before = get_job(job["id"])

    rc, ack = _cli(capsys, "hold", "hold-me", "--minutes", "5", "--reason", "inspect", "--json")
    # Accepted is PENDING (the run has not reached a tool boundary), never "held"/"paused".
    assert rc == 0 and ack["accepted"] and ack["state"] == "pending"
    assert ack["execution_id"] == newest and hold_status(older)["state"] == "none"

    claim_lost = threading.Event()
    gate = ToolBoundaryHold(newest, SimpleNamespace(), claim_lost, poll_seconds=0.05)
    boundary = threading.Thread(target=gate, daemon=True)
    boundary.start()
    try:
        assert _wait(lambda: hold_status(newest)["state"] == "held")
        rc, status = _cli(capsys, "hold-status", job["id"], "--json")
        assert rc == 0 and status["state"] == "held" and status["hold_id"] == ack["hold_id"]

        rc, out = _cli(capsys, "resume-hold", job["id"], "--hold-id", "0" * 32)
        assert rc == 1 and "hold_mismatch" in out
        # Proving an absence: give the 0.05 s gate several polls to (wrongly) release.
        time.sleep(0.2)  # health: allow HX013 -- the gate must stay held across several poll cycles
        assert boundary.is_alive() and hold_status(newest)["state"] == "held"

        rc, out = _cli(capsys, "resume-hold", job["id"])
        assert rc == 0 and "Resume sent" in out
        boundary.join(10)
        assert not boundary.is_alive() and hold_status(newest)["state"] == "resumed"

        # The same hold id again is stale: refused, never a second release.
        rc, out = _cli(capsys, "resume-hold", job["id"], "--hold-id", ack["hold_id"])
        assert rc == 1 and "refused" in out
    finally:
        claim_lost.set()
        boundary.join(10)
    # One attempt was held and resumed; the job's schedule and enabled state never moved.
    assert get_job(job["id"]) == before


def test_resume_of_a_hold_from_an_attempt_that_is_no_longer_newest_is_refused(capsys):
    from cron.executions import finish_execution
    from cron.jobs import create_job, get_job
    from cron.run_hold import _read, hold_status

    job = create_job("check the feed", "every 2h", name="hold-me")
    first = _running_attempt(job["id"])
    rc, ack = _cli(capsys, "hold", job["id"], "--json")
    assert rc == 0 and ack["execution_id"] == first
    before = get_job(job["id"])

    finish_execution(first, success=True)  # the held attempt ended; a new fire starts
    second = _running_attempt(job["id"])

    rc, out = _cli(capsys, "resume-hold", job["id"], "--hold-id", ack["hold_id"])
    assert rc == 1 and "hold_mismatch" in out
    assert _read(second, "resume") == {} and _read(first, "resume") == {}
    assert hold_status(second)["state"] == "none"
    rc, out = _cli(capsys, "resume-hold", job["id"])
    assert rc == 1 and "nothing to resume" in out
    assert get_job(job["id"]) == before
