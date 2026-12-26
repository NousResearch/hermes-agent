"""Invariant: one ``idempotency_key`` yields one task, even under concurrent create.

``create_task`` documents that an existing non-archived task with the key is
returned instead of a duplicate. Sequentially that holds; across processes the
key lookup used to run before the write transaction against a non-unique
index, so two simultaneous creates both missed the lookup and both inserted
(duplicates in 38-39 of 40 isolated trials on two hosts).

The writers are separate processes (spawn), each with its own SQLite
connection, released together by a barrier so their lookups overlap.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

WRITERS = 4
TRIALS = 20
JOIN_TIMEOUT_S = 120


def _race_key(trial: int) -> str:
    return f"race-{trial}"


def _create_same_key_each_trial(db_path: str, trials: int, barrier, results) -> None:
    """Child process: per trial, open a fresh connection, wait, create, report."""
    for trial in range(trials):
        conn = kbc.connect(Path(db_path))
        try:
            barrier.wait()
            task_id = kb.create_task(conn, title="same request", idempotency_key=_race_key(trial))
        finally:
            conn.close()
        results.put((trial, task_id))


@pytest.fixture
def kanban_db_path(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return kb.kanban_db_path()


def _rows_for_key(db_path: Path, key: str) -> int:
    conn = kbc.connect(db_path)
    try:
        return conn.execute(
            "SELECT count(*) FROM tasks WHERE idempotency_key = ?", (key,)
        ).fetchone()[0]
    finally:
        conn.close()


def test_sequential_same_idempotency_key_returns_one_task(kanban_db_path):
    conn = kbc.connect(kanban_db_path)
    try:
        first = kb.create_task(conn, title="same request", idempotency_key="seq")
        second = kb.create_task(conn, title="same request", idempotency_key="seq")
    finally:
        conn.close()
    assert first == second
    assert _rows_for_key(kanban_db_path, "seq") == 1


def test_concurrent_same_idempotency_key_creates_one_task(kanban_db_path):
    context = mp.get_context("spawn")
    barrier = context.Barrier(WRITERS)
    results = context.Queue()
    writers = [
        context.Process(
            target=_create_same_key_each_trial,
            args=(str(kanban_db_path), TRIALS, barrier, results),
        )
        for _ in range(WRITERS)
    ]
    for writer in writers:
        writer.start()
    returned: dict[int, set[str]] = {trial: set() for trial in range(TRIALS)}
    try:
        for _ in range(WRITERS * TRIALS):
            trial, task_id = results.get(timeout=JOIN_TIMEOUT_S)
            returned[trial].add(task_id)
    finally:
        for writer in writers:
            writer.join(timeout=JOIN_TIMEOUT_S)
            if writer.is_alive():
                writer.kill()
    assert [w.exitcode for w in writers] == [0] * WRITERS

    rows = {trial: _rows_for_key(kanban_db_path, _race_key(trial)) for trial in range(TRIALS)}
    bad = {
        trial: f"rows={rows[trial]} distinct_ids={len(returned[trial])}"
        for trial in range(TRIALS)
        if rows[trial] != 1 or len(returned[trial]) != 1
    }
    assert not bad, (
        f"{len(bad)}/{TRIALS} trials with {WRITERS} concurrent writers broke "
        f"one-task-per-key ({sum(rows.values()) - TRIALS} extra rows): {bad}"
    )
