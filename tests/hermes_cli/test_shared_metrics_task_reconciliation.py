"""Crash/restart task reconciliation: task runs a dead process left open are counted once by the next
start, only on positive proof the owner is gone; a live owner's ledger and opted-out homes are untouched."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from hermes_cli.observability import relay_shared_metrics, shared_metrics_process
from hermes_cli.observability.shared_metrics_tasks import ledger_dir, report_dead_task_ledgers
from tests.hermes_cli.test_shared_metrics_task_lifecycle import _rows

pytest_plugins = ["tests.hermes_cli.test_shared_metrics_task_lifecycle"]

_METRIC = "hermes.task_reconciliation.count"


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _open_task(task_id: str, platform: str = "api_server") -> None:
    relay_shared_metrics.start_task_run(session_id="s", task_id=task_id, platform=platform)


def test_dead_owner_ledger_counted_once_live_owner_kept(real_relay):
    """Two open API tasks in a process that then dies (its ledger renamed to a gone pid): exactly two
    interrupted rows, the ledger deleted after the save, and a replay adds nothing. The live process's
    own ledger (fresh state, owner alive) is kept and never reported."""
    _open_task("t1")
    _open_task("t2")
    own = ledger_dir(real_relay) / f"{os.getpid()}.json"
    record = json.loads(own.read_text())
    assert record["open"] == {"api|api": 2} and record["state"] == "running"

    dead_pid = _dead_pid()
    dead = ledger_dir(real_relay) / f"{dead_pid}.json"
    dead.write_text(json.dumps({**record, "pid": dead_pid}))
    # A live owner with an unreadable start time stays (never "no current holder" => reclaim).
    live = ledger_dir(real_relay) / f"{os.getppid()}.json"
    live.write_text(json.dumps({**record, "pid": os.getppid(), "start_time": None}))

    report_dead_task_ledgers(real_relay)
    report_dead_task_ledgers(real_relay)  # replay

    rows = _rows(real_relay, _METRIC)
    assert rows == [({"entrypoint": "api", "event": "interrupted", "execution_surface": "api"}, 2)]
    assert not dead.exists() and live.exists() and own.exists()

    # Graceful close (an API client disconnect ends the turn interrupted in-process): ledger emptied.
    for task_id in ("t1", "t2"):
        relay_shared_metrics.finish_task_run(
            session_id="s", task_id=task_id, platform="api_server", result={"interrupted": True},
        )
    assert not own.exists()


def test_collection_off_leaves_no_ledger_and_reports_nothing(real_relay, monkeypatch):
    """Opt-out: a revoked runtime drops its own ledger at exit, and the opt-out purge deletes a dead
    process's ledger unreported (zero rows, zero files)."""
    _open_task("t1")
    assert any(ledger_dir(real_relay).iterdir())
    dead_pid = _dead_pid()
    (ledger_dir(real_relay) / f"{dead_pid}.json").write_text(json.dumps(
        {"pid": dead_pid, "start_time": None, "state": "running", "open": {"api|api": 1}}
    ))
    monkeypatch.setattr("hermes_cli.config.read_raw_config_readonly", dict)
    relay_shared_metrics.shutdown_runtimes()
    shared_metrics_process.purge_pending_receipts(real_relay)
    report_dead_task_ledgers(real_relay)

    assert not ledger_dir(real_relay).exists()
    assert _rows(real_relay, _METRIC) == []


def test_purged_live_tasks_do_not_return_after_reenable(real_relay):
    _open_task("before")
    shared_metrics_process.purge_pending_receipts(real_relay)
    _open_task("after")
    own = ledger_dir(real_relay) / f"{os.getpid()}.json"
    assert json.loads(own.read_text())["open"] == {"api|api": 1}
    relay_shared_metrics.finish_task_run(session_id="s", task_id="before", platform="api_server", result={})
    assert json.loads(own.read_text())["open"] == {"api|api": 1}
    relay_shared_metrics.finish_task_run(session_id="s", task_id="after", platform="api_server", result={})
    assert not own.exists()
