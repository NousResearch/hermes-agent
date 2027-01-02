"""Prompt-refresh epoch allocation uses the state_meta primary key index (#181779).

Before this fix, request_prompt_refresh filtered with substr(key, 1, ?) = ?, forcing a
full scan of state_meta while holding the in-process state.db writer mutex and
BEGIN IMMEDIATE. On stores with thousands of unrelated gateway/admission keys, that scan
could starve concurrent transcript writes in other chats.
"""

from __future__ import annotations

import sqlite3

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.prompt_refresh import (
    PROFILE_KEY,
    SESSION_KEY_PREFIX,
    prompt_refresh_epoch,
    request_prompt_refresh,
)


def _seed_unrelated_meta_keys(holder: StoreHolder, count: int) -> None:
    def _do(conn) -> None:
        conn.executemany(
            "INSERT OR REPLACE INTO state_meta (key, value) VALUES (?, ?)",
            [(f"gateway.admission.result.v1.{i}", "{}") for i in range(count)],
        )

    holder._execute_write(_do)


def test_request_prompt_refresh_uses_state_meta_key_index(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    holder = StoreHolder(path)
    try:
        _seed_unrelated_meta_keys(holder, 4_000)
        assert request_prompt_refresh(holder) == 1
        assert request_prompt_refresh(holder, "sess-1") == 2
    finally:
        holder.close()

    statements: list[str] = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    holder = StoreHolder(path)
    try:
        statements.clear()
        epoch = request_prompt_refresh(holder, "sess-2")
    finally:
        holder.close()
        monkeypatch.undo()

    assert epoch == 3
    reads = [
        s for s in statements
        if s.lstrip().split(None, 1)[0].upper() == "SELECT" and "state_meta" in s
    ]
    assert reads, statements
    plan_conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        plans = [row[3] for sql in reads for row in plan_conn.execute("EXPLAIN QUERY PLAN " + sql)]
    finally:
        plan_conn.close()

    meta_ops = [p for p in plans if "state_meta" in p]
    assert meta_ops, plans
    assert all("USING INDEX" in p or "USING COVERING INDEX" in p for p in meta_ops), meta_ops


def test_request_prompt_refresh_vm_steps_bounded_by_refresh_keys(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    holder = StoreHolder(path)
    try:
        _seed_unrelated_meta_keys(holder, 4_000)
        assert request_prompt_refresh(holder) == 1
        assert request_prompt_refresh(holder, "sess-a") == 2
    finally:
        holder.close()

    steps = [0]
    counting = [False]
    real_connect = sqlite3.connect

    def tick() -> int:
        if counting[0]:
            steps[0] += 10
        return 0

    def metered_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_progress_handler(tick, 10)
        return conn

    monkeypatch.setattr(sqlite3, "connect", metered_connect)
    holder = StoreHolder(path)
    try:
        counting[0] = True
        epoch = request_prompt_refresh(holder, "sess-b")
        counting[0] = False
    finally:
        holder.close()
        monkeypatch.undo()

    assert epoch == 3
    # An indexed lookup + upsert over 3 refresh keys takes ~200 VM steps;
    # a full table scan over 4,000 unrelated keys takes >20,000 VM steps.
    assert steps[0] < 2_000, f"expected indexed lookup, took ~{steps[0]} SQLite VM steps"


def test_request_prompt_refresh_ignores_non_prefix_neighbors(tmp_path):
    path = tmp_path / "state.db"
    holder = StoreHolder(path)
    try:
        def _seed(conn) -> None:
            conn.executemany(
                "INSERT OR REPLACE INTO state_meta (key, value) VALUES (?, ?)",
                [
                    (PROFILE_KEY, "4"),
                    (SESSION_KEY_PREFIX + "s1", "7"),
                    # Neighbor keys outside the exact prefix must not influence the counter.
                    (PROFILE_KEY + ";other", "999"),
                    (PROFILE_KEY + "2", "888"),
                ],
            )

        holder._execute_write(_seed)
        assert request_prompt_refresh(holder, "s2") == 8
        assert prompt_refresh_epoch(holder, "s2") == 8
        assert prompt_refresh_epoch(holder, "s1") == 7
    finally:
        holder.close()
