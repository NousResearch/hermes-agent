"""Behavior-contract tests for atomic durable recovery cleanup on user /stop and /new."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any, cast

import pytest

import gateway.run_turn_setup_guard as setup_guard
from gateway.platforms.base import MessageEvent
from gateway.run import _AGENT_PENDING_SENTINEL
from gateway.run_restored_delivery import resume_pending_candidates
from gateway.turn_lease import SessionTurnLeaseRegistry
from tests.gateway.test_active_turn_recovery import (
    ACTIVE_TURN_MAX_AGE_SECONDS,
    _close_store_handles,
    _db_runner,
    _entry_for,
    _make_db_store,
    _make_source,
)


@pytest.fixture(autouse=True)
def _ci_safe_cleanup_wait(monkeypatch):
    """Avoid sub-2s timing assumptions on loaded CI workers for non-wedged tests."""
    monkeypatch.setattr(setup_guard, "DURABLE_CLEANUP_WAIT_S", 5.0)


def _stop_runner(tmp_path):
    runner, store = _db_runner(tmp_path)
    runner.adapters = {}
    runner._pending_slash_confirmations = {}
    runner._authorize_source_prepared = lambda *_a, **_kw: asyncio.sleep(0, result=True)  # type: ignore[method-assign]
    runner._hm_stop_owner_turn = lambda *_a, **_kw: asyncio.sleep(0)  # type: ignore[method-assign]
    return runner, store


@pytest.mark.asyncio
async def test_stop_and_busy_new_clear_active_turn_and_resume_pending(tmp_path):
    """User /stop and busy /new durably CAS-clear active_turn_token + resume_pending so a crash
    before unwind never resurrects the stopped turn or counts a stuck-loop strike."""
    for label, i_reason, inv_reason in (
        ("stop-hung", "stop", "stop_command"),
        ("busy-new", "new", "new_command"),
    ):
        case_dir = tmp_path / label
        runner, store = _stop_runner(case_dir)
        source = _make_source(label)
        entry = await runner.async_session_store.get_or_create_session(source)
        key = entry.session_key
        assert store.mark_resume_pending(key, reason="restart_interrupted") is True

        event = MessageEvent(text=label, source=source)
        assert await runner._mark_durable_active_turn(event, key) is True
        state = runner._session_state(key)
        state.turn.agent = SimpleNamespace(session_id=entry.session_id, interrupt=lambda *a, **kw: None)
        state.turn.event = event
        runner._begin_session_run_generation(key)

        await runner._interrupt_and_clear_session(
            key, source, interrupt_reason=i_reason, invalidation_reason=inv_reason,
        )
        _close_store_handles(store)

        restarted, rstore = _stop_runner(case_dir)
        try:
            assert rstore.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
            assert rstore.recover_interrupted_turns(ACTIVE_TURN_MAX_AGE_SECONDS) == 0
            assert [e.session_key for e in (resume_pending_candidates(restarted) or [])] == []
            reloaded = _entry_for(rstore, source)
            assert (reloaded.active_turn_token, reloaded.resume_pending) == (None, False)
        finally:
            _close_store_handles(rstore)


@pytest.mark.asyncio
async def test_idle_stop_clears_resume_pending_and_preserves_delivery_handoff_token(tmp_path):
    runner, store = _stop_runner(tmp_path)
    try:
        idle_src = _make_source("stop-idle")
        idle_entry = await runner.async_session_store.get_or_create_session(idle_src)
        assert store.mark_resume_pending(idle_entry.session_key, reason="restart_timeout") is True
        await runner._handle_stop_command(MessageEvent(text="/stop", source=idle_src))
        assert _entry_for(store, idle_src).resume_pending is False

        handoff_src = _make_source("stop-handoff")
        handoff_entry = await runner.async_session_store.get_or_create_session(handoff_src)
        tok = store.mark_turn_active(handoff_entry.session_key)
        assert tok is not None
        assert store.mark_resume_pending(handoff_entry.session_key, reason="restart_timeout") is True
        await runner._handle_stop_command(MessageEvent(text="/stop", source=handoff_src))
        # Active token owned by delivery handoff survives idle /stop (and same_owner keeps resume).
        assert _entry_for(store, handoff_src).active_turn_token == tok
    finally:
        _close_store_handles(store)


def test_snapshot_stop_targets_multi_key_token_selection(tmp_path):
    """Multi-key snapshot attaches expected_token only to marker_key, falling back to keys[0]
    when marker_key is omitted."""
    store = _make_db_store(tmp_path)
    try:
        e1 = store.get_or_create_session(_make_source("snap-k1"))
        e2 = store.get_or_create_session(_make_source("snap-k2"))
        store.mark_resume_pending(e1.session_key, reason="restart_interrupted")
        store.mark_resume_pending(e2.session_key, reason="restart_interrupted")

        by_key = {
            t.session_key: t
            for t in store.snapshot_stop_targets(
                [e1.session_key, e2.session_key], marker_key=e2.session_key, marker_token="tok-2",
            )
        }
        assert by_key[e1.session_key].expected_token is None
        assert by_key[e2.session_key].expected_token == "tok-2"

        fallback = {
            t.session_key: t
            for t in store.snapshot_stop_targets(
                [e1.session_key, e2.session_key], marker_key=None, marker_token="tok-1",
            )
        }
        assert fallback[e1.session_key].expected_token == "tok-1"
        assert fallback[e2.session_key].expected_token is None
    finally:
        _close_store_handles(store)


def test_clear_stopped_turn_state_guards_each_owner_condition_independently(tmp_path):
    """Each CAS guard (expected_session_id, same_owner, same_mark, resume-only) is checked."""
    store = _make_db_store(tmp_path)
    try:
        source = _make_source("stop-cas-matrix")
        entry = store.get_or_create_session(source)
        key, sid = entry.session_key, entry.session_id
        tok1 = store.mark_turn_active(key)
        assert store.mark_resume_pending(key, reason="restart_interrupted") is True
        mark1 = _entry_for(store, source).last_resume_marked_at

        # 1. Wrong session_id preserves resume_pending while exact UUID4 token still clears.
        assert store.clear_stopped_turn_state(
            key, expected_session_id="other-sid", expected_token=None,
            clear_resume=True, expected_resume_marked_at=mark1,
        ) == (False, False)
        assert store.clear_stopped_turn_state(
            key, expected_session_id="other-sid", expected_token=tok1,
            clear_resume=True, expected_resume_marked_at=mark1,
        ) == (True, False)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (None, True)
        tok1 = store.mark_turn_active(key)

        # 2. Newer resume mark preserves resume_pending while still clearing matching tok1.
        assert store.mark_resume_pending(key, reason="restart_timeout") is True
        assert store.clear_stopped_turn_state(
            key, expected_session_id=sid, expected_token=tok1,
            clear_resume=True, expected_resume_marked_at=mark1,
        ) == (True, False)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (None, True)

        # 3. Successor token preserves resume_pending even when mark matches.
        mark2 = _entry_for(store, source).last_resume_marked_at
        tok2 = store.mark_turn_active(key)
        assert store.clear_stopped_turn_state(
            key, expected_session_id=sid, expected_token=tok1,
            clear_resume=True, expected_resume_marked_at=mark2,
        ) == (False, False)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (tok2, True)

        # 4. Resume-only clear when token is absent returns (False, True).
        assert tok2 is not None
        assert store.clear_turn_active(key, tok2) is True
        assert store.clear_stopped_turn_state(
            key, expected_session_id=sid, expected_token="pending-tok",
            clear_resume=True, expected_resume_marked_at=mark2,
        ) == (False, True)
        assert (_entry_for(store, source).active_turn_token, _entry_for(store, source).resume_pending) == (None, False)

        # 5. In-place session_id rotation mid-clear (compression tip) causes publish_locked to
        # reject (True, True); _persist_entry_candidate loops back to _prepare, which re-evaluates
        # (True, False) — clearing the still-owned token while preserving rotated resume_pending.
        tok3 = store.mark_turn_active(key)
        assert tok3 is not None
        assert store.mark_resume_pending(key, reason="restart_interrupted") is True
        mark3 = _entry_for(store, source).last_resume_marked_at
        real_save = store._save_entry
        rotated = False

        def _save_then_rotate(*args, **kwargs):
            nonlocal rotated
            res = real_save(*args, **kwargs)
            if not rotated:
                rotated = True
                with store._lock:
                    entry.session_id = "child-mid-clear-sid"
            return res

        store._save_entry = _save_then_rotate  # type: ignore[method-assign]
        try:
            assert store.clear_stopped_turn_state(
                key, expected_session_id=sid, expected_token=tok3,
                clear_resume=True, expected_resume_marked_at=mark3,
            ) == (True, False)
        finally:
            store._save_entry = real_save  # type: ignore[method-assign]
    finally:
        _close_store_handles(store)

    reopened_rot = _make_db_store(tmp_path)
    try:
        rot_entry = _entry_for(reopened_rot, source)
        assert (rot_entry.session_id, rot_entry.active_turn_token, rot_entry.resume_pending) == (
            "child-mid-clear-sid", None, True,
        )
    finally:
        _close_store_handles(reopened_rot)


@pytest.mark.asyncio
async def test_mark_durable_active_turn_cancellation_and_publish_reject_reconcile(tmp_path):
    """Covers cancel before prepare, cancel during save, publish rejection after in-place
    session_id rotation (reconciles SQLite immediately), and cancel after commit."""
    runner, store = _stop_runner(tmp_path)
    source = _make_source("stop-mid-write")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key

    # 1. Late worker after CancelledError sees cancel_event set and aborts before write.
    captured: list[Any] = []
    event_late = MessageEvent(text="late", source=source)

    async def _cancel_before_worker(sk: str, *, token=None, expected_session_id=None, cancel_event=None):
        captured.append((sk, token, expected_session_id, cancel_event))
        raise asyncio.CancelledError

    cast(Any, runner)._async_session_store = SimpleNamespace(
        _store=store, mark_turn_active=_cancel_before_worker, clear_turn_active=runner.async_session_store.clear_turn_active,
    )
    with pytest.raises(asyncio.CancelledError):
        await runner._mark_durable_active_turn(event_late, key, expected_session_id=entry.session_id)
    sk, tok, exp_sid, cancel_ev = captured[0]
    assert store.mark_turn_active(sk, token=tok, expected_session_id=exp_sid, cancel_event=cancel_ev) is None
    assert _entry_for(store, source).active_turn_token is None

    # 2. Cancel during _save_entry compensates durably on SQLite reopen.
    inflight_cancel = threading.Event()
    real_save = store._save_entry

    def _save_and_cancel(*args, **kwargs):
        res = real_save(*args, **kwargs)
        inflight_cancel.set()
        return res

    store._save_entry = _save_and_cancel  # type: ignore[method-assign]
    try:
        assert store.mark_turn_active(
            key, token="tok-inflight", expected_session_id=entry.session_id, cancel_event=inflight_cancel,
        ) is None
    finally:
        store._save_entry = real_save  # type: ignore[method-assign]
    assert _entry_for(store, source).active_turn_token is None

    # 3. In-place session_id rotation mid-save (e.g. compression tip before its own save) causes
    # publish_locked to reject; _persist_entry_candidate must reconcile SQLite immediately.
    rotated_once = False

    def _save_then_rotate_sid(*args, **kwargs):
        nonlocal rotated_once
        res = real_save(*args, **kwargs)
        if not rotated_once:
            rotated_once = True
            with store._lock:
                entry.session_id = "child-rotated-sid"
        return res

    store._save_entry = _save_then_rotate_sid  # type: ignore[method-assign]
    try:
        assert store.mark_turn_active(
            key, token="tok-rejected-publish", expected_session_id=exp_sid,
        ) is None
    finally:
        store._save_entry = real_save  # type: ignore[method-assign]
    _close_store_handles(store)
    reopened = _make_db_store(tmp_path)
    try:
        reopened_entry = _entry_for(reopened, source)
        assert reopened_entry.session_id == "child-rotated-sid"
        assert reopened_entry.active_turn_token is None
        assert reopened.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
        assert reopened.recover_interrupted_turns(ACTIVE_TURN_MAX_AGE_SECONDS) == 0
    finally:
        _close_store_handles(reopened)

    # 4. Committed-before-cancel keeps pre-attached token on event for finally CAS cleanup.
    runner2, store2 = _stop_runner(tmp_path)
    event_committed = MessageEvent(text="committed", source=source)

    async def _write_then_cancel(sk: str, *, token=None, expected_session_id=None, cancel_event=None):
        assert store2.mark_turn_active(sk, token=token, expected_session_id=expected_session_id, cancel_event=cancel_event) == token
        raise asyncio.CancelledError

    cast(Any, runner2)._async_session_store = SimpleNamespace(
        _store=store2, mark_turn_active=_write_then_cancel, clear_turn_active=runner2.async_session_store.clear_turn_active,
    )
    with pytest.raises(asyncio.CancelledError):
        await runner2._mark_durable_active_turn(event_committed, key, expected_session_id="child-rotated-sid")
    assert await runner2._clear_durable_active_turn(event_committed) is True
    assert _entry_for(store2, source).active_turn_token is None
    _close_store_handles(store2)


@pytest.mark.asyncio
async def test_idle_stop_does_not_adopt_resume_mark_installed_during_session_resolve_await(tmp_path):
    """A resume_pending mark installed while _handle_stop_command awaits get_or_create_session
    survives because the idle snapshot is taken before the first await."""
    runner, store = _stop_runner(tmp_path)
    source = _make_source("stop-idle-race")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key
    real_get = runner.async_session_store.get_or_create_session

    async def _get_and_mark(src):
        resolved = await real_get(src)
        store.mark_resume_pending(key, reason="restart_timeout")
        return resolved

    cast(Any, runner)._async_session_store = SimpleNamespace(
        _store=store,
        get_or_create_session=_get_and_mark,
        clear_stopped_turn_state=runner.async_session_store.clear_stopped_turn_state,
    )
    await runner._handle_stop_command(MessageEvent(text="/stop", source=source))
    try:
        assert _entry_for(store, source).resume_pending is True
        assert _entry_for(store, source).resume_reason == "restart_timeout"
    finally:
        _close_store_handles(store)


def test_mark_turn_active_cancel_during_snapshot_retry_reconciles_sqlite(tmp_path):
    """Cancel during delayed-full-snapshot retry reconciles SQLite to memory before returning
    False — preserving shutdown-drain resume_pending and successor active_turn_token."""
    # Case A: delayed full snapshot + shutdown-drain resume_pending + cancel during retry.
    store = _make_db_store(tmp_path / "case_a")
    source = _make_source("stop-snapshot-retry")
    entry = store.get_or_create_session(source)
    key = entry.session_key
    cancel = threading.Event()
    delayed_snapshot: list[tuple[dict[str, Any], int]] = []
    real_save = store._save_entry
    injected = False

    def _save_then_delayed_snapshot_and_cancel(*args, **kwargs):
        nonlocal injected
        res = real_save(*args, **kwargs)
        if not injected:
            injected = True
            with store._lock:
                entry.resume_pending = True
                entry.resume_reason = "restart_timeout"
                delayed_snapshot.append(store._snapshot_routing_locked())
            cancel.set()
        return res

    store._save_entry = _save_then_delayed_snapshot_and_cancel  # type: ignore[method-assign]
    try:
        assert store.mark_turn_active(
            key, token="tok-retry-orphan", expected_session_id=entry.session_id, cancel_event=cancel,
        ) is None
    finally:
        store._save_entry = real_save  # type: ignore[method-assign]

    reopened_before = _make_db_store(tmp_path / "case_a")
    try:
        re = _entry_for(reopened_before, source)
        assert (re.active_turn_token, re.resume_pending, re.resume_reason) == (None, True, "restart_timeout")
        assert reopened_before.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
    finally:
        _close_store_handles(reopened_before)

    snap_data, snap_gen = delayed_snapshot[0]
    store._persist_routing_data(snap_data, snap_gen)
    _close_store_handles(store)
    reopened_after = _make_db_store(tmp_path / "case_a")
    try:
        assert (_entry_for(reopened_after, source).active_turn_token, _entry_for(reopened_after, source).resume_pending) == (None, True)
    finally:
        _close_store_handles(reopened_after)

    # Case B: successor active_turn_token survives retry reconciliation.
    store_b = _make_db_store(tmp_path / "case_b")
    source_b = _make_source("stop-snapshot-retry-successor")
    entry_b = store_b.get_or_create_session(source_b)
    cancel_b = threading.Event()
    real_save_b = store_b._save_entry
    injected_b = False

    def _save_then_successor_and_cancel(*args, **kwargs):
        nonlocal injected_b
        res = real_save_b(*args, **kwargs)
        if not injected_b:
            injected_b = True
            with store_b._lock:
                entry_b.active_turn_token = "tok-successor"
                store_b._snapshot_routing_locked()
            cancel_b.set()
        return res

    store_b._save_entry = _save_then_successor_and_cancel  # type: ignore[method-assign]
    try:
        assert store_b.mark_turn_active(
            entry_b.session_key, token="tok-old", expected_session_id=entry_b.session_id, cancel_event=cancel_b,
        ) is None
    finally:
        store_b._save_entry = real_save_b  # type: ignore[method-assign]
    _close_store_handles(store_b)
    reopened_b = _make_db_store(tmp_path / "case_b")
    try:
        assert _entry_for(reopened_b, source_b).active_turn_token == "tok-successor"
    finally:
        _close_store_handles(reopened_b)


@pytest.mark.parametrize(
    ("case_name", "start_successor", "fail_first_cas"),
    [
        ("solo", False, False),
        ("solo_retry", False, True),
        ("successor", True, False),
    ],
)
@pytest.mark.asyncio
async def test_wedged_marker_writer_unblocks_stop_and_finalizer_and_reconciles(
    tmp_path, monkeypatch, case_name, start_successor, fail_first_cas,
):
    """A real thread stalled in _save_entry holding key_write_lock must not delay adapter
    interruption or block /stop slot release or finalizer lease release, must deduplicate onto
    one tracked background task, and must reconcile SQLite on unblock."""
    monkeypatch.setattr(setup_guard, "DURABLE_CLEANUP_WAIT_S", 0.05)
    case_dir = tmp_path / case_name
    runner, store = _stop_runner(case_dir)
    source = _make_source(f"stop-wedged-{case_name}")
    entry = await runner.async_session_store.get_or_create_session(source)
    key = entry.session_key
    store.mark_resume_pending(key, reason="restart_interrupted")

    entered_save = threading.Event()
    release_save = threading.Event()
    real_save = store._save_entry
    stalled_once = False

    def _stalling_save(*args, **kwargs):
        nonlocal stalled_once
        if not stalled_once:
            stalled_once = True
            entered_save.set()
            release_save.wait(timeout=10.0)
        return real_save(*args, **kwargs)

    store._save_entry = _stalling_save  # type: ignore[method-assign]
    cas_calls = 0
    if fail_first_cas:
        real_clear = store.clear_stopped_turn_state

        def _flaky_clear(*args, **kwargs):
            nonlocal cas_calls
            cas_calls += 1
            if cas_calls == 1:
                raise RuntimeError("transient sqlite busy")
            return real_clear(*args, **kwargs)

        store.clear_stopped_turn_state = _flaky_clear  # type: ignore[method-assign]

    adapter_saw_scheduled_before_wait: list[bool] = []
    new_followup = MessageEvent(text="follow-up during wait", source=source)
    discard_ran = asyncio.Event()

    class _FastAdapter:
        def __init__(self) -> None:
            self._pending_messages: dict[str, Any] = {key: MessageEvent(text="stale", source=source)}

        async def interrupt_session_activity(self, session_key, chat_id):
            pending_now = cast(Any, runner)._pending_durable_cleanups
            # Proves tracked cleanup was scheduled synchronously BEFORE adapter interruption
            # AND the bounded wait has not yet run (wedged latch still False).
            adapter_saw_scheduled_before_wait.append(
                len(pending_now) == 1
                and not release_save.is_set()
                and not any(w[0] for _, w in pending_now.values())
            )

        def get_pending_message(self, session_key):
            discard_ran.set()
            return self._pending_messages.pop(session_key, None)

    fast_adapter = _FastAdapter()
    runner.adapters[source.platform] = cast(Any, fast_adapter)
    runner._turn_leases = SessionTurnLeaseRegistry()
    event1 = MessageEvent(text="wedged", source=source)
    state = runner._session_state(key)
    state.turn.agent = _AGENT_PENDING_SENTINEL
    state.turn.event = event1
    gen = runner._begin_session_run_generation(key)
    await runner._hmwa_acquire_turn_lease(key, gen, entry, [])

    mark_t1 = asyncio.create_task(
        runner._mark_durable_active_turn(event1, key, expected_session_id=entry.session_id)
    )
    try:
        await asyncio.to_thread(entered_save.wait, 5.0)
        assert entered_save.is_set()

        async def _queue_followup_during_wait() -> None:
            await asyncio.wait_for(discard_ran.wait(), timeout=2.5)
            # Proves /stop is still inside await_bounded_durable_cleanup (not already done)
            # when the new human follow-up arrives, so reverting the ordering fails RED.
            assert not stop_task.done()
            pending_now = cast(Any, runner)._pending_durable_cleanups
            assert not any(w[0] for _, w in pending_now.values())
            fast_adapter._pending_messages[key] = new_followup

        stop_task = asyncio.create_task(
            runner._interrupt_and_clear_session(
                key, source, interrupt_reason="user_stop", invalidation_reason="stop_command_pending",
            )
        )
        followup_task = asyncio.create_task(_queue_followup_during_wait())
        await asyncio.wait_for(stop_task, timeout=2.5)
        await asyncio.wait_for(followup_task, timeout=2.5)
        assert adapter_saw_scheduled_before_wait == [True]
        assert fast_adapter._pending_messages.get(key) is new_followup
        assert runner._running_agents.get(key) is None
        assert len(runner._background_tasks) == 1
        pending = cast(Any, runner)._pending_durable_cleanups
        assert len(pending) == 1

        await asyncio.wait_for(runner._clear_durable_active_turn(event1), timeout=2.5)
        runner._release_running_agent_state(key, run_generation=gen)
        runner._release_turn_lease(key, gen)
        assert runner._held_turn_lease(key, gen) is None
        assert len(runner._background_tasks) == 1
        assert len(pending) == 1

        gen2 = runner._begin_session_run_generation(key)
        await asyncio.wait_for(runner._hmwa_acquire_turn_lease(key, gen2, entry, []), timeout=2.5)
        assert runner._release_turn_lease(key, gen2) is True

        event2 = None
        mark_t2 = None
        if start_successor:
            event2 = MessageEvent(text="successor", source=source)
            mark_t2 = asyncio.create_task(
                runner._mark_durable_active_turn(event2, key, expected_session_id=entry.session_id)
            )

        release_save.set()
        await asyncio.wait_for(mark_t1, timeout=5.0)
        if mark_t2 is not None:
            assert await asyncio.wait_for(mark_t2, timeout=5.0) is True
        bg = list(runner._background_tasks)
        if bg:
            await asyncio.wait_for(asyncio.gather(*bg, return_exceptions=True), timeout=5.0)
        assert len(runner._background_tasks) == 0
        assert len(pending) == 0
        if fail_first_cas:
            assert cas_calls == 2
    finally:
        release_save.set()
        store._save_entry = real_save  # type: ignore[method-assign]
        _close_store_handles(store)

    reopened = _make_db_store(case_dir)
    try:
        reopened_entry = _entry_for(reopened, source)
        if start_successor:
            assert event2 is not None
            assert reopened_entry.active_turn_token == getattr(event2, "_gateway_active_turn_token", None)
            assert reopened_entry.active_turn_token is not None
        else:
            assert reopened_entry.active_turn_token is None
            assert reopened_entry.resume_pending is False
            assert reopened.turn_strikes(ACTIVE_TURN_MAX_AGE_SECONDS) == {}
            assert reopened.recover_interrupted_turns(ACTIVE_TURN_MAX_AGE_SECONDS) == 0
    finally:
        _close_store_handles(reopened)


@pytest.mark.asyncio
async def test_durable_cleanup_direct_background_and_foreground_cancellation(tmp_path):
    """Direct cancellation of a tracked background cleanup task (clean or unwinding foreground)
    must not abort slot/lease release; fresh cancellation of /stop during CAS or adapter
    interruption must propagate CancelledError, still drop the slot, and still clear markers."""
    runner, store = _stop_runner(tmp_path)
    gate = asyncio.Event()
    try:
        # 1. Direct background cancellation on clean foreground caller.
        started = asyncio.Event()

        async def _slow() -> bool:
            started.set()
            await gate.wait()
            return True

        key_c = setup_guard.DurableCleanupKey(kind="token", session_key="k-cancel", expected_token="tok-c")
        caller = asyncio.create_task(setup_guard.run_bounded_durable_cleanup(runner, key_c, _slow))
        await asyncio.wait_for(started.wait(), timeout=2.5)
        bg_task = next(iter(runner._background_tasks))
        bg_task.cancel()
        assert await asyncio.wait_for(caller, timeout=2.5) == (False, False)
        assert bg_task.cancelled()

        # 2. Direct background cancellation while foreground turn is already unwinding (cancelling()==1).
        started_u = asyncio.Event()
        entered_finally = asyncio.Event()
        reached_release = False

        async def _slow_u() -> bool:
            started_u.set()
            await gate.wait()
            return True

        async def _cancelled_turn() -> None:
            nonlocal reached_release
            try:
                await gate.wait()
            finally:
                entered_finally.set()
                key_u = setup_guard.DurableCleanupKey(kind="token", session_key="k-unwind", expected_token="tok-u")
                assert await setup_guard.run_bounded_durable_cleanup(runner, key_u, _slow_u) == (False, False)
                reached_release = True

        turn_task = asyncio.create_task(_cancelled_turn())
        await asyncio.sleep(0)
        turn_task.cancel()
        await asyncio.wait_for(entered_finally.wait(), timeout=2.5)
        await asyncio.wait_for(started_u.wait(), timeout=2.5)
        bg_u = next(iter(runner._background_tasks))
        bg_u.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=2.5)
        assert reached_release is True
        assert bg_u.cancelled()

        # 3. Fresh cancellation of /stop during adapter.interrupt_session_activity still runs
        # pre-scheduled durable cleanup AND drops the invalidated turn slot.
        src_a = _make_source("stop-adapter-cancel")
        entry_a = store.get_or_create_session(src_a)
        key_a = entry_a.session_key
        store.mark_resume_pending(key_a, reason="restart_interrupted")
        ev_a = MessageEvent(text="running", source=src_a)
        tok_a = store.mark_turn_active(key_a)
        cast(Any, ev_a)._gateway_active_turn_session_key = key_a
        cast(Any, ev_a)._gateway_active_turn_token = tok_a
        st_a = runner._session_state(key_a)
        st_a.turn.agent = _AGENT_PENDING_SENTINEL
        st_a.turn.event = ev_a
        runner._begin_session_run_generation(key_a)

        adapter_entered = asyncio.Event()

        class _HangingAdapter:
            async def interrupt_session_activity(self, session_key, chat_id):
                adapter_entered.set()
                await gate.wait()

        runner.adapters[src_a.platform] = cast(Any, _HangingAdapter())
        stop_task = asyncio.create_task(
            runner._interrupt_and_clear_session(
                key_a, src_a, interrupt_reason="user_stop", invalidation_reason="stop_command_pending",
            )
        )
        await asyncio.wait_for(adapter_entered.wait(), timeout=2.5)
        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop_task, timeout=2.5)
        assert runner._running_agents.get(key_a) is None
        bg = list(runner._background_tasks)
        if bg:
            await asyncio.wait_for(asyncio.gather(*bg, return_exceptions=True), timeout=5.0)
        assert _entry_for(store, src_a).active_turn_token is None
        assert _entry_for(store, src_a).resume_pending is False

        # 4. Cancelling idle /stop while durable cleanup is stalled still interrupts background
        # delegations and terminates snapshotted chat processes BEFORE awaiting durable cleanup,
        # while the pre-scheduled cleanup finishes in the background.
        src_i = _make_source("stop-idle-cancel")
        entry_i = store.get_or_create_session(src_i)
        key_i = entry_i.session_key
        store.mark_resume_pending(key_i, reason="restart_timeout")
        cleanup_entered = asyncio.Event()
        release_cleanup = asyncio.Event()
        real_clear = runner.async_session_store.clear_stopped_turn_state

        async def _stalled_clear(*args, **kwargs):
            cleanup_entered.set()
            await release_cleanup.wait()
            return await real_clear(*args, **kwargs)

        interrupted_calls: list[str] = []
        killed_process_batches: list[list[str]] = []
        import agent.subagents.background as bg_mod
        import gateway.stop_processes as sp_mod
        orig_interrupt = bg_mod.interrupt_for_session
        orig_chat_pids = sp_mod.chat_process_ids
        orig_stop_procs = sp_mod.stop_chat_processes

        def _record_interrupt(*, session_key: str, reason: str, parent_session_id: str = "") -> int:
            interrupted_calls.append(session_key)
            return 1

        async def _record_stop_procs(pids):
            killed_process_batches.append(list(pids))
            return len(pids)

        cast(Any, bg_mod).interrupt_for_session = _record_interrupt
        cast(Any, sp_mod).chat_process_ids = lambda *_a, **_kw: ["proc-1"]
        cast(Any, sp_mod).stop_chat_processes = _record_stop_procs
        orig_store_wrapper = runner._async_session_store
        cast(Any, runner)._async_session_store = SimpleNamespace(
            _store=store,
            get_or_create_session=orig_store_wrapper.get_or_create_session,
            clear_stopped_turn_state=_stalled_clear,
        )
        try:
            idle_task = asyncio.create_task(
                runner._handle_stop_command(MessageEvent(text="/stop", source=src_i))
            )
            await asyncio.wait_for(cleanup_entered.wait(), timeout=2.5)
            idle_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(idle_task, timeout=2.5)
            assert interrupted_calls == [key_i]
            assert killed_process_batches == [["proc-1"]]
            release_cleanup.set()
            bg_idle = list(runner._background_tasks)
            if bg_idle:
                await asyncio.wait_for(asyncio.gather(*bg_idle, return_exceptions=True), timeout=5.0)
            assert _entry_for(store, src_i).resume_pending is False
        finally:
            release_cleanup.set()
            cast(Any, bg_mod).interrupt_for_session = orig_interrupt
            cast(Any, sp_mod).chat_process_ids = orig_chat_pids
            cast(Any, sp_mod).stop_chat_processes = orig_stop_procs
            cast(Any, runner)._async_session_store = orig_store_wrapper

        # 5. Fallback /stop interrupts ALL live fallback runs (re-checking _still_same_run to
        # protect replacements) BEFORE awaiting stalled durable cleanup — cancelling during the
        # cleanup wait leaves every original run interrupted, slots dropped, and processes killed.
        src_fb = _make_source("stop-fallback-cancel")
        runner.adapters.pop(src_fb.platform, None)
        store.get_or_create_session(src_fb)
        fb_src1 = _make_source("stop-fb-1")
        fb_src2 = _make_source("stop-fb-2")
        fb_e1 = store.get_or_create_session(fb_src1)
        fb_e2 = store.get_or_create_session(fb_src2)
        fb_k1, fb_k2 = fb_e1.session_key, fb_e2.session_key
        fb_t1 = store.mark_turn_active(fb_k1)
        fb_t2 = store.mark_turn_active(fb_k2)
        fb_interrupted: list[str] = []
        for fb_k, fb_e, fb_src, fb_t in ((fb_k1, fb_e1, fb_src1, fb_t1), (fb_k2, fb_e2, fb_src2, fb_t2)):
            fb_ev = MessageEvent(text="fb", source=fb_src)
            cast(Any, fb_ev)._gateway_active_turn_session_key = fb_k
            cast(Any, fb_ev)._gateway_active_turn_token = fb_t
            st = runner._session_state(fb_k)
            st.turn.agent = SimpleNamespace(
                session_id=fb_e.session_id,
                interrupt=lambda *_a, _k=fb_k, **_kw: fb_interrupted.append(_k),
            )
            st.turn.event = fb_ev
            runner._begin_session_run_generation(fb_k)

        fb_cleanup_entered = asyncio.Event()
        fb_release_cleanup = asyncio.Event()
        fb_killed: list[list[str]] = []

        async def _fb_stalled_clear(*args, **kwargs):
            fb_cleanup_entered.set()
            await fb_release_cleanup.wait()
            return await real_clear(*args, **kwargs)

        async def _fb_stop_procs(pids):
            fb_killed.append(sorted(pids))
            return len(pids)

        orig_same_chat = runner._same_chat_runs
        orig_sibling = runner._sibling_thread_run_keys
        orig_chat_scoped = runner._chat_scoped_run_keys
        cast(Any, runner)._same_chat_runs = lambda *_a, **_kw: [fb_k1, fb_k2]
        cast(Any, runner)._sibling_thread_run_keys = lambda *_a, **_kw: []
        cast(Any, runner)._chat_scoped_run_keys = lambda *_a, **_kw: [fb_k1, fb_k2]
        cast(Any, sp_mod).chat_process_ids = lambda keys, *_a, **_kw: set(keys)
        cast(Any, sp_mod).stop_chat_processes = _fb_stop_procs
        cast(Any, runner)._async_session_store = SimpleNamespace(
            _store=store,
            get_or_create_session=orig_store_wrapper.get_or_create_session,
            clear_stopped_turn_state=_fb_stalled_clear,
        )
        try:
            fb_task = asyncio.create_task(
                runner._handle_stop_command(MessageEvent(text="/stop", source=src_fb))
            )
            await asyncio.wait_for(fb_cleanup_entered.wait(), timeout=2.5)
            # Both fallback keys were already interrupted synchronously before the deferred wait.
            assert set(fb_interrupted) == {fb_k1, fb_k2}
            assert runner._running_agents.get(fb_k1) is None
            assert runner._running_agents.get(fb_k2) is None
            fb_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(fb_task, timeout=2.5)
            fb_release_cleanup.set()
            bg_fb = list(runner._background_tasks)
            if bg_fb:
                await asyncio.wait_for(asyncio.gather(*bg_fb, return_exceptions=True), timeout=5.0)
            assert fb_killed and {fb_k1, fb_k2}.issubset(set(fb_killed[0]))
            assert _entry_for(store, fb_src1).active_turn_token is None
            assert _entry_for(store, fb_src2).active_turn_token is None
        finally:
            fb_release_cleanup.set()
            cast(Any, runner)._same_chat_runs = orig_same_chat
            cast(Any, runner)._sibling_thread_run_keys = orig_sibling
            cast(Any, runner)._chat_scoped_run_keys = orig_chat_scoped
            cast(Any, sp_mod).chat_process_ids = orig_chat_pids
            cast(Any, sp_mod).stop_chat_processes = orig_stop_procs
            cast(Any, runner)._async_session_store = orig_store_wrapper
    finally:
        _close_store_handles(store)
