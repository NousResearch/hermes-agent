"""Regression tests for the bounded compression-lock wait.

Root cause being fixed: when a turn's compression pass found the durable session
lock held by a concurrent compressor (typically a ``gateway_hygiene`` pass whose
aux call runs 200-325 s), it sat out immediately and the turn ended with a soft
deferral notice, stranding in-progress tool work. ``_wait_for_compression_lock``
now polls the same acquire until the holder finishes, the wait budget expires,
or a cancel source fires — instead of giving up on the first contention.
"""

from __future__ import annotations

import time
import types
from pathlib import Path

import pytest

from agent import conversation_compression as cc
from agent.conversation_compression import COMPRESSION_LOCK_WAIT_STATUS, _wait_for_compression_lock
from agent.session_activity import ActivityProvenance
from tests.agent.test_compression_concurrent_fork import _build_agent_with_db
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _fake_lease(sid: str = "LOCK_WAIT_TEST", holder: str = "waiter", live_holder: str = "winner"):
    """Minimal lease double: ``_try_acquire_durable_lock`` only reads ttl/sid/holder and
    stamps watermark/attest_bound onto it. The fake coordination repository reports
    ``live_holder`` as the current lock row; set ``lease.store.coordination.holder_row[0]``
    to ``None`` to simulate a lock subsystem that swallowed its own write error
    (no row to confirm)."""
    holder_row = [live_holder]
    store = types.SimpleNamespace(
        messages=types.SimpleNamespace(active_watermark=lambda _sid: types.SimpleNamespace(last_active=7)),
        coordination=types.SimpleNamespace(
            get_compression_lock_holder=lambda *, session_id: holder_row[0],
        ),
    )
    store.coordination.holder_row = holder_row
    return types.SimpleNamespace(
        sid=sid, holder=holder, ttl=300.0, store=store, db=None,
        watermark=None, attest_bound=None,
    )


def _fake_agent(**overrides):
    agent = types.SimpleNamespace(
        _interrupt_requested=False,
        _compression_lock_wait_seconds=30.0,
    )
    agent._status_calls: list = []
    agent._touch_calls: list = []
    agent._emit_status = lambda message: agent._status_calls.append(message)
    agent._touch_activity = lambda desc, **kw: agent._touch_calls.append((desc, kw))
    for key, value in overrides.items():
        setattr(agent, key, value)
    return agent


def test_wait_zero_budget_restores_immediate_sitout():
    """``_compression_lock_wait_seconds = 0`` must not poll at all (old behavior opt-in)."""
    calls: list = []

    def _never(*_a, **_kw):
        calls.append(1)
        return False

    acquired = _wait_for_compression_lock(
        _fake_agent(_compression_lock_wait_seconds=0), _fake_lease(), None, _never,
    )
    assert acquired is False
    assert calls == []


def test_wait_returns_true_when_holder_releases():
    """The core fix: a holder that finishes mid-wait lets the waiter take the lock."""
    attempts: list = []

    def _scripted(sid, holder, ttl_seconds=None):
        attempts.append((sid, holder, ttl_seconds))
        return len(attempts) >= 3  # False, False, True

    agent = _fake_agent()
    lease = _fake_lease()
    acquired = _wait_for_compression_lock(agent, lease, None, _scripted)

    assert acquired is True
    assert len(attempts) == 3
    assert attempts[0] == ("LOCK_WAIT_TEST", "waiter", 300.0)
    assert lease.watermark == 7  # captured from the fake store on success


def test_wait_exits_fast_when_lock_subsystem_reports_no_holder(monkeypatch):
    """A False acquire with no live holder row means the lock subsystem swallowed
    its own write error (the repository maps it to False on purpose) — waiting
    cannot help. The wait must sit out after two consecutive holder-less polls
    instead of burning the budget, and must not surface the 'another path is
    compressing' status while no holder is confirmed."""
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.02)
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_STATUS_EVERY_SECONDS", 0.01)
    attempts: list = []

    def _always_held(sid, holder, ttl_seconds=None):
        attempts.append(1)
        return False

    lease = _fake_lease()
    lease.store.coordination.holder_row[0] = None  # subsystem error: no row to confirm
    agent = _fake_agent(_compression_lock_wait_seconds=30.0)
    started = time.monotonic()
    acquired = _wait_for_compression_lock(agent, lease, None, _always_held)
    elapsed = time.monotonic() - started

    assert acquired is False
    assert len(attempts) == 2  # two holder-less polls, not 30 s of polling
    assert elapsed < 1.0
    assert COMPRESSION_LOCK_WAIT_STATUS not in agent._status_calls


def test_wait_tolerates_one_holderless_poll_then_recovers(monkeypatch):
    """The holder may release between a failed acquire and the holder check, so a
    single holder-less poll is not conclusive — the next acquire claims the freed
    row and the wait proceeds to success."""
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.02)
    attempts: list = []

    def _scripted(sid, holder, ttl_seconds=None):
        attempts.append(1)
        return len(attempts) >= 2  # False, True

    lease = _fake_lease()
    lease.store.coordination.holder_row[0] = None  # released between acquire and check

    acquired = _wait_for_compression_lock(
        _fake_agent(_compression_lock_wait_seconds=30.0), lease, None, _scripted,
    )

    assert acquired is True
    assert len(attempts) == 2


def test_wait_budget_exhaustion_returns_false(monkeypatch):
    """A holder that never finishes must still end the wait at the budget."""
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.02)
    attempts: list = []

    def _always_held(sid, holder, ttl_seconds=None):
        attempts.append(1)
        return False

    started = time.monotonic()
    acquired = _wait_for_compression_lock(
        _fake_agent(_compression_lock_wait_seconds=0.2), _fake_lease(), None, _always_held,
    )
    elapsed = time.monotonic() - started

    assert acquired is False
    assert len(attempts) >= 2
    assert elapsed >= 0.15  # actually waited near the budget, did not bail early


def test_wait_interrupt_short_circuits_without_polling():
    """An interrupted turn must not keep polling behind a lock it will never use."""
    calls: list = []

    def _never(*_a, **_kw):
        calls.append(1)
        return False

    acquired = _wait_for_compression_lock(
        _fake_agent(_interrupt_requested=True), _fake_lease(), None, _never,
    )
    assert acquired is False
    assert calls == []


def test_wait_fence_cancellation_short_circuits_without_polling():
    calls: list = []

    def _never(*_a, **_kw):
        calls.append(1)
        return False

    fence = types.SimpleNamespace(is_cancelled=True)
    acquired = _wait_for_compression_lock(_fake_agent(), _fake_lease(), fence, _never)
    assert acquired is False
    assert calls == []


def test_wait_emits_status_and_touches_activity_between_polls(monkeypatch):
    """The wait must be visible (one edited compaction bubble) and keep activity fresh."""
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.02)
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_STATUS_EVERY_SECONDS", 0.02)

    def _always_held(sid, holder, ttl_seconds=None):
        return False

    agent = _fake_agent(_compression_lock_wait_seconds=0.2)
    acquired = _wait_for_compression_lock(agent, _fake_lease(), None, _always_held)

    assert acquired is False
    assert COMPRESSION_LOCK_WAIT_STATUS in agent._status_calls
    assert any(
        desc == "context compression lock wait"
        and kw.get("provenance") == ActivityProvenance.AGENT_COMPRESSION
        for desc, kw in agent._touch_calls
    )


def test_wait_bad_budget_falls_back_to_default(monkeypatch):
    """A non-numeric budget must not crash the turn; it falls back to the default."""
    monkeypatch.setattr(cc, "_DEFAULT_COMPRESSION_LOCK_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.02)

    def _always_held(sid, holder, ttl_seconds=None):
        return False

    started = time.monotonic()
    acquired = _wait_for_compression_lock(
        _fake_agent(_compression_lock_wait_seconds="not-a-number"), _fake_lease(), None, _always_held,
    )
    elapsed = time.monotonic() - started

    assert acquired is False
    assert elapsed < 5  # used the (patched) default, did not hang


def test_lock_contender_waits_and_compresses_after_holder_releases(tmp_path: Path, monkeypatch):
    """End-to-end reproduction: hygiene holds the lock, then finishes — the turn proceeds.

    Before the fix this path sat out immediately and ended the turn with a soft
    deferral notice; now it waits and compresses in place.

    Contention is deterministic: a wall-clock release timer races with agent
    construction (the holder can drop before the waiter's first poll), so the
    winner is released from inside the lock API once the waiter has polled a few
    times — the wait loop is guaranteed to run.
    """
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.1)
    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_STATUS_EVERY_SECONDS", 0.1)

    db = storage_handle(tmp_path)
    session_id = "LOCK_WAIT_E2E"
    seed_session(db, session_id, "test")
    coord = db.coordination
    assert coord.try_acquire_compression_lock(session_id=session_id, holder="winner", ttl_seconds=60)

    real_try_acquire = coord.try_acquire_compression_lock
    real_release = coord.release_compression_lock
    failed_polls: list[int] = []

    def _spy_try_acquire(*, session_id: str, holder: str, ttl_seconds: float = 300.0) -> bool:
        result = real_try_acquire(session_id=session_id, holder=holder, ttl_seconds=ttl_seconds)
        if not result and holder != "winner":
            failed_polls.append(1)
            if len(failed_polls) == 3:
                real_release(session_id=session_id, holder="winner")
        return result

    monkeypatch.setattr(coord, "try_acquire_compression_lock", _spy_try_acquire)

    agent = _build_agent_with_db(db, session_id)
    agent._compression_lock_wait_seconds = 30
    status_events: list[tuple[str, str]] = []
    agent.status_callback = lambda event, message: status_events.append((event, message))
    messages = [{"role": "user", "content": f"m{i}"} for i in range(20)]

    returned, _system_prompt = agent._compress_context(messages, "sys", approx_tokens=120_000)

    # The waiter actually waited, then took over instead of sitting out.
    assert len(failed_polls) >= 3
    assert returned is not messages
    assert getattr(agent, "_compression_skipped_due_to_lock", None) is None
    # The wait line was surfaced (lifecycle kind at the agent; gateways retag it).
    assert any(COMPRESSION_LOCK_WAIT_STATUS in str(message) for _event, message in status_events)
    # The lease we acquired was released on completion.
    assert coord.get_compression_lock_holder(session_id=session_id) is None


def test_lock_contender_sits_out_when_wait_budget_exhausted(tmp_path: Path, monkeypatch):
    """Exhausted budget keeps the old terminal lifecycle: sit out, warn once, close cleanly."""
    from agent.conversation_compression import COMPACTION_DONE_STATUS

    monkeypatch.setattr(cc, "_COMPRESSION_LOCK_WAIT_POLL_SECONDS", 0.02)

    db = storage_handle(tmp_path)
    session_id = "LOCK_WAIT_EXHAUSTED"
    seed_session(db, session_id, "test")
    assert db.coordination.try_acquire_compression_lock(
        session_id=session_id, holder="winner", ttl_seconds=60,
    )

    agent = _build_agent_with_db(db, session_id)
    agent._compression_lock_wait_seconds = 0.2
    status_events: list[tuple[str, str]] = []
    agent.status_callback = lambda event, message: status_events.append((event, message))
    messages = [{"role": "user", "content": f"m{i}"} for i in range(20)]

    returned, _system_prompt = agent._compress_context(messages, "sys", approx_tokens=120_000)

    assert returned is messages
    assert getattr(agent, "_compression_skipped_due_to_lock", None) == "winner"
    assert status_events.count(("compacted", COMPACTION_DONE_STATUS)) == 1
    # The winner still owns the lock — the waiter never touched it.
    assert db.coordination.get_compression_lock_holder(session_id=session_id) == "winner"