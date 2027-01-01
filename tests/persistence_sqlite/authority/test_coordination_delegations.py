"""The transaction shape of the SQLite delegation-ledger verbs: the sweeps take owners as data, touch only rows
unchanged since the caller's read, open no connection and probe no process inside the transaction, and reach the
writer with the ledger's 10 s patience. What each verb stores is in ``tests/contracts/authority``."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Iterable

import pytest

import agent.subagents.background as ad
from gateway.status import get_process_start_time
from persistence.authority.coordination import DelegationRecovery, OwnerStamp, RecordedOwner
from persistence.sqlite._holder import StoreHolder
from tests.contracts.authority.test_coordination import dead_pid
from tests.persistence_sqlite.authority.conftest import NOW
from tests.persistence_sqlite.conftest import store_for
from agent.subagents.redaction import redact_child_result

pytestmark = pytest.mark.usefixtures("clock")

LIVE_PID = os.getpid()
LIVE_STARTED = get_process_start_time(LIVE_PID)
DEAD_PID = dead_pid()

_COLUMNS = ("delegation_id", "origin_session", "origin_ui_session_id", "parent_session_id", "state", "dispatched_at",
            "completed_at", "updated_at", "event_json", "result_json", "delivery_state", "delivery_attempts",
            "delivered_at", "owner_pid", "owner_started_at", "task_json", "delivery_claim", "delivery_claimed_at",
            "origin_session_id")


def dump(path: Path, tables: Iterable[str]) -> dict[str, Any]:
    """Every row and the column list of each named table that exists."""
    with sqlite3.connect(path) as conn:
        present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        out: dict[str, Any] = {}
        for table in tables:
            if table in present:
                out[table] = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
                out[table + ".columns"] = [row[1] for row in conn.execute(f"PRAGMA table_info('{table}')")]
    return out


def row(delegation_id: str, **values: Any) -> dict[str, Any]:
    """A terminal row with a pending delivery, owned by a dead process, unless ``values`` say otherwise."""
    event = {"type": "async_delegation", "delegation_id": delegation_id, "status": "completed", "summary": "done",
             "session_key": "agent:main:cli", "completed_at": NOW - 600}
    base = {"delegation_id": delegation_id, "origin_session": "agent:main:cli", "origin_ui_session_id": "ui-1",
            "parent_session_id": "parent-1", "state": "completed", "dispatched_at": NOW - 3600,
            "completed_at": NOW - 600, "updated_at": NOW - 600, "event_json": json.dumps(event),
            "result_json": json.dumps({"status": "completed", "summary": "done"}), "delivery_state": "pending",
            "delivery_attempts": 0, "delivered_at": None, "owner_pid": DEAD_PID, "owner_started_at": 11,
            "task_json": json.dumps({"goal": "g", "is_batch": False}), "delivery_claim": None,
            "delivery_claimed_at": None, "origin_session_id": ""}
    base.update(values)
    return base


def seed_rows(path, rows: list[dict[str, Any]]) -> None:
    StoreHolder(path).close()
    with sqlite3.connect(path) as conn:
        conn.executemany(f"INSERT INTO async_delegations ({', '.join(_COLUMNS)}) VALUES "
                         f"({', '.join('?' for _ in _COLUMNS)})", [tuple(r[c] for c in _COLUMNS) for r in rows])


def test_redaction_is_idempotent_on_its_own_output():
    """``record_unit_child`` stores the caller-redacted entry and does not redact the stored partial again."""
    value = {"results": [{"task_index": 0, "summary": "sk-ant-api03-" + "c" * 40, "error": "Bearer abcdefghijklmnop0123456789"},
                         {"task_index": 1, "status": "completed", "summary": "password=hunter2hunter2"}],
             "partial": True, "summary": "ghp_" + "d" * 36}
    once = redact_child_result(value)
    assert redact_child_result(once) == once


# ── transaction shape ─────────────────────────────────────────────────────────

class _Forbidden:
    """Raises on use: a liveness probe or a new connection inside a verb."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"{self.what} called inside a coordination verb")


def _forbid_probes_and_connections(monkeypatch) -> None:
    from gateway import status
    for name in ("_pid_exists", "get_process_start_time", "start_time_fingerprints_match"):
        monkeypatch.setattr(status, name, _Forbidden(f"gateway.status.{name}"))
    monkeypatch.setattr(ad, "_owner_liveness", _Forbidden("the owner liveness probe"))
    monkeypatch.setattr(sqlite3, "connect", _Forbidden("sqlite3.connect"))


def _ready(backend, scope, rows):
    seed_rows(store_for(scope), rows)
    coord = backend.open(scope).coordination
    coord.get_delegation(delegation_id="warm")  # open the writer and a pooled reader before the forbidden window
    return coord


def test_orphan_sweep_takes_owners_as_data_and_skips_rows_changed_since_the_read(backend, scope_a, monkeypatch, clock):
    coord = _ready(backend, scope_a, [row("a"), row("b"), row("c"), row("live", owner_pid=LIVE_PID)])
    dead = frozenset(o for o in coord.list_orphan_completion_owners(now=NOW) if o.pid == DEAD_PID)
    assert dead == {RecordedOwner(pid=DEAD_PID, started_at=11)}
    assert coord.claim_delivery(delegation_id="b", claim_id="consumer") is True  # claimed after the owner read
    with sqlite3.connect(store_for(scope_a)) as conn:
        conn.execute("UPDATE async_delegations SET owner_pid=?, owner_started_at=? WHERE delegation_id='c'",
                     (LIVE_PID, LIVE_STARTED))
    _forbid_probes_and_connections(monkeypatch)
    offered = coord.sweep_orphaned_completions(now=NOW, dead_owners=dead)
    monkeypatch.undo()
    assert [item.delegation_id for item in offered] == ["a"]
    assert coord.get_delegation(delegation_id="b").delivery_attempts == 1


def test_recovery_writes_only_rows_unchanged_since_the_inflight_read(backend, scope_a, monkeypatch, clock):
    coord = _ready(backend, scope_a, [row("x", state="running", event_json=None),
                                      row("y", state="running", event_json=None)])
    inflight = coord.list_inflight_delegations()
    clock.now += 1
    coord.record_unit_child(delegation_id="y", entry={"task_index": 0, "status": "completed"})
    _forbid_probes_and_connections(monkeypatch)
    written = coord.recover_abandoned_delegations(recoveries=[
        DelegationRecovery(delegation_id=item.delegation_id, expected_state=item.state, expected_updated_at=item.updated_at,
                           completed_at=NOW, event={"status": "unknown"}, result={"status": "unknown"})
        for item in inflight])
    monkeypatch.undo()
    assert written == 1
    assert coord.get_delegation(delegation_id="x").state == "unknown"
    assert coord.get_delegation(delegation_id="y").state == "running"


LEDGER_WRITES: dict[str, Callable[[Any], Any]] = {
    "record_delegation_dispatch": lambda c: c.record_delegation_dispatch(
        delegation_id="n", origin_session="k", origin_ui_session_id="", parent_session_id=None, dispatched_at=NOW,
        owner=OwnerStamp(pid=1, started_at=1), task={}),
    "prune_delegation_ledger": lambda c: c.prune_delegation_ledger(),
    "record_delegation_completion": lambda c: c.record_delegation_completion(
        delegation_id="a", state="completed", completed_at=NOW, event={}, result={}),
    "record_unit_child": lambda c: c.record_unit_child(delegation_id="a", entry={"task_index": 0}),
    "recover_abandoned_delegations": lambda c: c.recover_abandoned_delegations(recoveries=[]),
    "take_replayable_completions": lambda c: c.take_replayable_completions(),
    "sweep_orphaned_completions": lambda c: c.sweep_orphaned_completions(now=NOW, dead_owners=frozenset()),
    "claim_delivery": lambda c: c.claim_delivery(delegation_id="a", claim_id="x"),
    "release_delivery": lambda c: c.release_delivery(delegation_id="a", claim_id="x"),
    "defer_delivery": lambda c: c.defer_delivery(delegation_id="a", claim_id="x"),
    "drop_delivery": lambda c: c.drop_delivery(delegation_id="a", claim_id="x"),
    "complete_delivery": lambda c: c.complete_delivery(delegation_id="a", claim_id="x"),
    "reopen_admitted_completion": lambda c: c.reopen_admitted_completion(delegation_id="a"),
    "delete_unscheduled_delegation": lambda c: c.delete_unscheduled_delegation(delegation_id="a", registration_id="r"),
}
LEDGER_READS: dict[str, Callable[[Any], Any]] = {
    "get_delegation": lambda c: c.get_delegation(delegation_id="a"),
    "list_finished_delegations": lambda c: c.list_finished_delegations(origin_ui_session_id="ui-1"),
    "list_inflight_delegations": lambda c: c.list_inflight_delegations(),
    "list_orphan_completion_owners": lambda c: c.list_orphan_completion_owners(now=NOW),
    "list_orphan_completions": lambda c: c.list_orphan_completions(now=NOW),
}


def _record_patience(monkeypatch) -> tuple[list[Any], list[Any]]:
    writes: list[Any] = []
    reads: list[Any] = []
    execute_write, read_ctx = StoreHolder._execute_write, StoreHolder._read_ctx_with_timeout

    def spy_write(self, fn, patience_s=None):
        writes.append(patience_s)
        return execute_write(self, fn, patience_s=patience_s)

    def spy_read(self, busy_timeout_s):
        reads.append(busy_timeout_s)
        return read_ctx(self, busy_timeout_s)
    monkeypatch.setattr(StoreHolder, "_execute_write", spy_write)
    monkeypatch.setattr(StoreHolder, "_read_ctx_with_timeout", spy_read)
    return writes, reads


@pytest.mark.parametrize("verb", sorted(LEDGER_WRITES))
def test_ledger_writes_reach_the_writer_with_ten_second_patience(backend, scope_a, monkeypatch, verb):
    coord = _ready(backend, scope_a, [row("a")])
    writes, _ = _record_patience(monkeypatch)
    LEDGER_WRITES[verb](coord)
    assert writes == [10.0]


@pytest.mark.parametrize("verb", sorted(LEDGER_READS))
def test_ledger_reads_wait_ten_seconds_for_the_lock(backend, scope_a, monkeypatch, verb):
    coord = _ready(backend, scope_a, [row("a")])
    writes, reads = _record_patience(monkeypatch)
    LEDGER_READS[verb](coord)
    assert (writes, reads) == ([], [10.0])
