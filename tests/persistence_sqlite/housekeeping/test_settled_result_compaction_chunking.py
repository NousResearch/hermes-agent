"""Chunked compaction of settled results: the maintenance verb runs its batch as several bounded
short write transactions instead of one long write, so concurrent writers interleave between
chunks, and a crash or lock contention mid-batch resumes from the last committed chunk without
loss or duplication. The state machine itself is pinned by the gate suite
(``test_settled_result_compaction.py``); these tests pin the transaction shape around it.
Design: MemorySystem knowledge/context/design/2026-12-20-hermes-state-db-lever-design.md §4.3."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.session_results import retain_result
from persistence.authority.vocabulary import RETRY_HORIZON_S
from persistence.sqlite._state.write import WriterMutexTimeout
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.housekeeping import _settled_results
from persistence.sqlite.housekeeping import maintenance as maint_mod
from tests.persistence_sqlite.authority._support import counted_transactions
from tests.persistence_sqlite.housekeeping.test_settled_result_compaction import (
    T0, _admit, _assert_drained, _is_compact, _settle,
)


class _HardStop(BaseException):
    """Stands in for a process death between chunk commits: not an ``OperationalError``, so the
    batch wrapper never catches it — exactly what a killed process leaves behind."""


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=T0)
    monkeypatch.setattr(_settled_results, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def owner(store):
    holder = store.holder()
    return holder, begin_runtime_epoch(holder, instance_id="owner")


def _settle_with(store, holder, epoch, sid, request, bulk):
    """The gate suite's ``_settle`` with an explicit transcript bulk, for byte-budget tests."""
    reply = f"reply to {request}"
    retain_result(store, epoch=epoch, row=(row := _admit(store, holder, epoch, sid, request)), result={
        "result": {"final_response": reply, "completed": True, "last_reasoning": bulk,
                   "messages": [{"role": "user", "content": f"ask {request}"},
                                {"role": "assistant", "content": None, "reasoning": bulk},
                                {"role": "assistant", "content": reply}]},
        "usage": {"input_tokens": 7, "output_tokens": 3}, "session_usage": {"input_tokens": 70}})
    return row["admission_id"]


def _state_seq(store):
    with store.holder()._read_ctx() as conn:
        raw = conn.execute("SELECT value FROM state_meta WHERE key=?",
                           (_settled_results.STATE_KEY,)).fetchone()[0]
    return json.loads(raw)["seq"]


def test_compaction_runs_as_several_short_write_transactions(store, owner, clock, monkeypatch):
    holder, epoch = owner
    monkeypatch.setattr(maint_mod, "_COMPACT_CHUNK_ROWS", 5)
    ids = [_settle(store, holder, epoch, f"s{n % 4}", f"r{n}") for n in range(20)]
    assert store.maintenance.compact_settled_results() == 0  # the mark tick: nothing aged yet
    clock.now = T0 + RETRY_HORIZON_S + 1
    with counted_transactions(store.holder()) as counts:
        assert store.maintenance.compact_settled_results() == 20
    # 20 results in chunks of 5: several committed write transactions, never one long write.
    assert counts["write"] >= 4
    assert all(_is_compact(store, aid) for aid in ids)
    _assert_drained(store, clock)


def test_a_crash_mid_batch_resumes_from_the_last_committed_chunk_without_loss_or_duplication(
        store, owner, clock, monkeypatch):
    holder, epoch = owner
    monkeypatch.setattr(maint_mod, "_COMPACT_CHUNK_ROWS", 5)
    ids = [_settle(store, holder, epoch, f"s{n % 4}", f"r{n}") for n in range(20)]
    assert store.maintenance.compact_settled_results() == 0  # the mark tick
    clock.now = T0 + RETRY_HORIZON_S + 1

    real_write = holder._execute_write
    calls = 0

    def die_on_third_chunk(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise _HardStop
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", die_on_third_chunk)
    with pytest.raises(_HardStop):
        store.maintenance.compact_settled_results()
    # The two committed chunks stand: rows 1-10 compacted, the cursor parked exactly after them —
    # a resume re-visits nothing lost and nothing twice.
    assert sum(_is_compact(store, aid) for aid in ids) == 10
    assert _state_seq(store) == 10

    monkeypatch.setattr(holder, "_execute_write", real_write)
    assert store.maintenance.compact_settled_results() == 10
    assert all(_is_compact(store, aid) for aid in ids)
    _assert_drained(store, clock)


def test_lock_contention_stops_the_batch_keeping_committed_chunks_and_the_next_tick_resumes(
        store, owner, clock, monkeypatch):
    holder, epoch = owner
    monkeypatch.setattr(maint_mod, "_COMPACT_CHUNK_ROWS", 5)
    ids = [_settle(store, holder, epoch, f"s{n % 4}", f"r{n}") for n in range(20)]
    assert store.maintenance.compact_settled_results() == 0  # the mark tick
    clock.now = T0 + RETRY_HORIZON_S + 1

    real_write = holder._execute_write
    calls = 0

    def locked_on_third_chunk(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise WriterMutexTimeout("the in-process writer is busy")
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", locked_on_third_chunk)
    # The early stop keeps the committed chunks; the contention never surfaces as a failure.
    assert store.maintenance.compact_settled_results() == 10
    assert sum(_is_compact(store, aid) for aid in ids) == 10
    assert _state_seq(store) == 10

    monkeypatch.setattr(holder, "_execute_write", real_write)
    assert store.maintenance.compact_settled_results() == 10
    assert all(_is_compact(store, aid) for aid in ids)
    _assert_drained(store, clock)


def test_a_byte_budget_splits_huge_blobs_across_transactions(store, owner, clock):
    holder, epoch = owner
    # Three ~1.1 MB results: the row backstop (8) would carry them in one pass; the byte
    # budget (2 MiB) is what splits them into short transactions.
    bulk = "weighing " * 60_000
    ids = [_settle_with(store, holder, epoch, f"s{n}", f"r{n}", bulk) for n in range(3)]
    assert store.maintenance.compact_settled_results() == 0  # the mark tick
    clock.now = T0 + RETRY_HORIZON_S + 1
    with counted_transactions(store.holder()) as counts:
        assert store.maintenance.compact_settled_results() == 3
    assert counts["write"] >= 2
    assert all(_is_compact(store, aid) for aid in ids)


def test_one_tick_never_exceeds_its_row_budget(store, owner, clock):
    holder, epoch = owner
    ids = [_settle(store, holder, epoch, f"s{n % 10}", f"r{n}") for n in range(100)]
    assert store.maintenance.compact_settled_results() == 0  # the mark tick
    clock.now = T0 + RETRY_HORIZON_S + 1
    # Chunks split the hold; the per-tick budget stays MAX_ROWS, whatever the chunk size.
    assert store.maintenance.compact_settled_results() == maint_mod.MAX_ROWS
    assert sum(_is_compact(store, aid) for aid in ids) == maint_mod.MAX_ROWS
    assert store.maintenance.compact_settled_results() == 100 - maint_mod.MAX_ROWS
    assert all(_is_compact(store, aid) for aid in ids)
    _assert_drained(store, clock)


def test_concurrent_writers_interleave_between_chunks(store, owner, clock, monkeypatch):
    holder, epoch = owner
    monkeypatch.setattr(maint_mod, "_COMPACT_CHUNK_ROWS", 5)
    ids = [_settle(store, holder, epoch, f"s{n % 4}", f"r{n}") for n in range(20)]
    assert store.maintenance.compact_settled_results() == 0  # the mark tick
    clock.now = T0 + RETRY_HORIZON_S + 1

    real_write = holder._execute_write
    first_chunk_done = threading.Event()
    resume_batch = threading.Event()
    calls = 0

    def pause_after_first_chunk(fn, *args, **kwargs):
        nonlocal calls
        res = real_write(fn, *args, **kwargs)
        calls += 1
        if calls == 1:
            first_chunk_done.set()
            resume_batch.wait(timeout=10.0)
        return res

    monkeypatch.setattr(holder, "_execute_write", pause_after_first_chunk)
    result: list[int] = []
    thread = threading.Thread(target=lambda: result.append(store.maintenance.compact_settled_results()))
    thread.start()
    try:
        assert first_chunk_done.wait(timeout=10.0)
        # The batch is paused between committed chunks: the writer mutex is free, and a live
        # writer lands cleanly instead of starving behind one long transaction.
        store.maintenance.register_backend_heartbeat(
            backend_id="live-gw", pid=1234, started_at=time.time(), profile="default", host="h")
    finally:
        resume_batch.set()
        thread.join(timeout=30.0)
    assert len(result) == 1 and result[0] == 20
    # 20 results in chunks of 5: at least four committed chunk transactions, plus the heartbeat.
    assert calls >= 5
    assert all(_is_compact(store, aid) for aid in ids)