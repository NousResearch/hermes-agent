"""Crash/restart task reconciliation: task runs a dead process left open are counted once by the next
start, only on positive proof the owner is gone; a live owner's ledger and opted-out homes are untouched."""

from __future__ import annotations

import json
import os
import subprocess
import sqlite3
import sys

from hermes_cli import lifecycle
from hermes_cli.observability import relay_shared_metrics, shared_metrics_process
from hermes_cli.observability.shared_metrics import tasks
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_cli.observability.shared_metrics.tasks import ledger_dir, report_dead_task_ledgers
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


_API = {"entrypoint": "api", "event": "interrupted", "execution_surface": "api"}


def _write_dead(home, open_counts: dict, name: str | None = None, start_time=None) -> os.PathLike:
    pid = _dead_pid()
    directory = ledger_dir(home)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name or f"{pid}.json")
    path.write_text(json.dumps({"pid": pid, "start_time": start_time, "state": "running", "open": open_counts}))
    return path


def _ensure_runtime() -> None:
    _open_task("warm")
    relay_shared_metrics.finish_task_run(session_id="s", task_id="warm", platform="api_server", result={})


def test_large_ledger_is_counted_in_full_as_totals(real_relay):
    """A dead process with far more open tasks than any row bound: every task is counted (totals,
    not one row per task) and the ledger is deleted only then."""
    _ensure_runtime()
    dead = _write_dead(real_relay, {"api|api": 5000, "cli|interactive": 65, "bogus|x": 3})
    report_dead_task_ledgers(real_relay)
    rows = sorted(_rows(real_relay, _METRIC), key=lambda r: sorted(r[0].items()))
    assert rows == sorted([
        (_API, 5000),
        ({"entrypoint": "interactive", "event": "interrupted", "execution_surface": "cli"}, 65),
        ({"entrypoint": "unknown", "event": "interrupted", "execution_surface": "unknown"}, 3),
    ], key=lambda r: sorted(r[0].items()))
    assert not dead.exists()


def test_store_failure_mid_ledger_commits_nothing_then_counts_exactly_once(real_relay, monkeypatch):
    """A failure after the first of two counter rows rolls the whole ledger back (no partial counts)
    and restores the file; the next pass counts every row exactly once."""
    _ensure_runtime()
    dead = _write_dead(real_relay, {"api|api": 2, "cli|interactive": 1})
    real = SharedMetricsStore._record_counter_in_transaction
    calls = []

    def flaky(connection, *args, **kwargs):
        if args[0] == _METRIC:  # other counter writes (task rows, exports) pass through untouched
            calls.append(args)
        if args[0] == _METRIC and len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error")
        return real(connection, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(SharedMetricsStore, "_record_counter_in_transaction", staticmethod(flaky))
        report_dead_task_ledgers(real_relay)
    assert len(calls) == 2 and _rows(real_relay, _METRIC) == [] and dead.exists()

    report_dead_task_ledgers(real_relay)
    assert sum(v for _, v in _rows(real_relay, _METRIC)) == 3 and not dead.exists()


def test_busy_store_is_never_deferred_and_keeps_the_ledger(real_relay, monkeypatch):
    """A locked store raises instead of queueing in memory: the ledger survives for a later pass."""
    _ensure_runtime()
    dead = _write_dead(real_relay, {"api|api": 2})
    database = real_relay / "telemetry" / "shared_metrics" / "metrics.sqlite3"
    holder = sqlite3.connect(database)
    holder.execute("BEGIN IMMEDIATE")
    try:
        with monkeypatch.context() as patched:
            patched.setattr(SharedMetricsStore, "_write", _short_write(SharedMetricsStore._write))
            report_dead_task_ledgers(real_relay)
        assert dead.exists()
    finally:
        holder.rollback()
        holder.close()
    report_dead_task_ledgers(real_relay)
    assert _rows(real_relay, _METRIC) == [(_API, 2)] and not dead.exists()


def _short_write(original):
    def write(self, *, busy_timeout_ms=50):
        return original(self, busy_timeout_ms=50)
    return write


def test_applied_ledger_whose_delete_failed_is_not_counted_again(real_relay, monkeypatch):
    """The once-only claim commits with the rows: a ledger handed back after its rows committed (the
    delete failed) is only deleted by the replay, never counted twice."""
    _ensure_runtime()
    dead = _write_dead(real_relay, {"api|api": 2})
    content = dead.read_text()
    report_dead_task_ledgers(real_relay)
    dead.write_text(content)  # as if the delete had failed after the commit
    report_dead_task_ledgers(real_relay)
    assert _rows(real_relay, _METRIC) == [(_API, 2)] and not dead.exists()


def test_live_owner_files_cannot_starve_dead_ledgers(real_relay, monkeypatch):
    """Live owners' ledgers at the front of the listing never use the applied budget, and the
    inspected window rotates, so a dead ledger after them is reached."""
    _ensure_runtime()
    monkeypatch.setattr(tasks, "MAX_FILES_INSPECTED_PER_START", 2)
    monkeypatch.setattr(tasks, "MAX_LEDGERS_PER_START", 1)
    directory = ledger_dir(real_relay)
    live = {"pid": os.getppid(), "start_time": None, "state": "running", "open": {"api|api": 1}}
    for name in ("1.json", "2.json", "3.json"):
        (directory / name).write_text(json.dumps(live))
    dead = _write_dead(real_relay, {"api|api": 1}, name="9.json")
    for _ in range(4):
        tasks._reset_for_tests()  # simulate a new process, with no in-memory scan cursor
        tasks.report_dead_task_ledgers_once(real_relay)
    assert _rows(real_relay, _METRIC) == [(_API, 1)] and not dead.exists()
    assert all((directory / n).exists() for n in ("1.json", "2.json", "3.json"))


def test_each_profile_runtime_recovers_its_own_ledgers_once(real_relay, monkeypatch):
    """Recovery is triggered by every profile runtime in that profile's own scope (a secondary
    multiplexed profile included), not only from the launch profile's process start; once per process."""
    started = []
    with monkeypatch.context() as patched:
        patched.setattr(tasks, "start_ledger_recovery", lambda home: started.append(str(home)))
        _ensure_runtime()
    assert started == [relay_shared_metrics._get_runtime().host.profile_key]

    dead = _write_dead(real_relay, {"api|api": 1})
    scanned = []
    original = tasks.report_dead_task_ledgers

    def spy(home):
        from hermes_constants import get_hermes_home

        scanned.append((str(home), str(get_hermes_home())))
        original(home)

    monkeypatch.setattr(tasks, "report_dead_task_ledgers", spy)
    tasks.report_dead_task_ledgers_once(real_relay)
    tasks.report_dead_task_ledgers_once(real_relay)  # once per process
    assert scanned == [(str(real_relay), str(real_relay))]
    assert _rows(real_relay, _METRIC) == [(_API, 1)] and not dead.exists()


def test_collection_off_settles_ledger_without_rows(real_relay, monkeypatch):
    dead = _write_dead(real_relay, {"api|api": 1})
    monkeypatch.setattr(relay_shared_metrics, "enabled", lambda: False)
    report_dead_task_ledgers(real_relay)
    assert not dead.exists() and _rows(real_relay, _METRIC) == []


def test_delegate_of_a_gateway_parent_keeps_the_parent_platform_on_its_terminal_row(real_relay):
    """A Telegram parent's delegate starts as gateway/telegram; its finish carries the raw
    ``platform="subagent"``, which must not turn the terminal row into ``plugin``."""
    parent = {"session_id": "tg", "task_id": "tg-t", "platform": "telegram"}
    lifecycle.invoke_hook("pre_llm_call", **parent)
    relay_shared_metrics.start_task_run(
        session_id="child", task_id="child-t", platform="subagent", parent_session_id="tg",
    )
    relay_shared_metrics.finish_task_run(
        session_id="child", task_id="child-t", platform="subagent", result={"completed": True},
    )
    relay_shared_metrics.finish_task_run(**parent, result={"completed": True})
    relay_shared_metrics.shutdown_runtimes()
    finished = sorted(
        (d["entrypoint"], d["execution_surface"], d.get("platform"), v)
        for d, v in _rows(real_relay, "hermes.task_run.finished")
    )
    assert finished == [("delegated", "gateway", "telegram", 1), ("gateway_message", "gateway", "telegram", 1)]
