"""Dispatcher-tick reads seek an index instead of scanning (regression for #167516).

The gateway's dispatcher ticks every board every ``kanban.dispatch_interval_seconds``. Each tick
runs ``reap_terminal_workers`` (via the reclaim phase) and ``recompute_ready``, which calls
``_has_sticky_block`` for every blocked card. Without matching indexes the reaper scanned the whole
``task_runs`` table and the sticky check read each blocked card's full event history and sorted it,
so a board with a long history spent most of each tick on disk reads.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kd

_LEGACY_TASK_RUNS = """
DROP TABLE task_runs;
CREATE TABLE task_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, profile TEXT, step_key TEXT,
    status TEXT NOT NULL, claim_lock TEXT, claim_expires INTEGER, worker_pid INTEGER,
    max_runtime_seconds INTEGER, last_heartbeat_at INTEGER, started_at INTEGER NOT NULL,
    ended_at INTEGER, outcome TEXT, summary TEXT, metadata TEXT, error TEXT
);
"""


def _seed(conn: sqlite3.Connection) -> None:
    with kbc.write_txn(conn):
        conn.executemany(
            "INSERT INTO task_runs (task_id, status, claim_lock, started_at, ended_at, "
            "worker_pid, worker_started_at, outcome) VALUES (?, 'done', ?, 1000, 2000, ?, ?, 'completed')",
            # A few closed runs keep a worker pid (owned by another host, so never signalled).
            [(f"t{i % 200}", "other-host:1", 1_000_000 + i if i % 100 == 0 else None,
              5 if i % 100 == 0 else None) for i in range(3000)],
        )
        events = []
        for t in range(200):
            kinds = ["heartbeat", "comment", "blocked", "unblocked", "gave_up"] * 4
            if t % 2:
                kinds.append("unblocked")  # newest block event says "unblocked": the gave_up lookup runs too
            events += [(f"t{t}", kind, '{"sticky": false}', 3000) for kind in kinds]
        conn.executemany(
            "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)", events)


def _board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, legacy: bool, analyze: bool) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    path = home / "kanban.db"
    if legacy:  # a board from before task_runs.worker_started_at existed
        raw = sqlite3.connect(path)
        raw.executescript(kb.SCHEMA_SQL)
        raw.executescript(_LEGACY_TASK_RUNS)
        raw.close()
    kb._INITIALIZED_PATHS.discard(str(path.resolve()))
    with kbc.connect_closing(db_path=path) as conn:
        _seed(conn)
        if analyze:  # planner statistics must not bring the scans back
            conn.execute("ANALYZE")
    return path


def _tick_reads(path: Path) -> list[str]:
    statements: list[str] = []
    with kbc.connect_closing(db_path=path) as conn:
        conn.set_trace_callback(statements.append)
        kd.reap_terminal_workers(conn, signal_fn=lambda pid, sig: None)
        for t in range(10):
            kb._has_sticky_block(conn, f"t{t}")
        conn.set_trace_callback(None)
    return [s for s in statements
            if s.lstrip().upper().startswith("SELECT") and ("task_runs" in s or "task_events" in s)]


@pytest.mark.parametrize("analyze", [False, True], ids=["no-stats", "analyzed"])
@pytest.mark.parametrize("legacy", [False, True], ids=["fresh", "upgraded"])
def test_dispatcher_tick_reads_need_no_scan_or_sort(tmp_path, monkeypatch, legacy, analyze):
    path = _board(tmp_path, monkeypatch, legacy=legacy, analyze=analyze)
    reads = _tick_reads(path)
    assert any("FROM task_runs" in s for s in reads), reads
    assert any("'gave_up'" in s for s in reads), reads

    plan_conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    plans = {sql: [row[3] for row in plan_conn.execute("EXPLAIN QUERY PLAN " + sql)] for sql in reads}
    plan_conn.close()
    slow = {sql: plan for sql, plan in plans.items()
            if any(step.startswith("SCAN ") or "TEMP B-TREE" in step for step in plan)}
    assert not slow, slow
