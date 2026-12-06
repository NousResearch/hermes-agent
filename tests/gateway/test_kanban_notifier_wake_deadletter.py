"""Wake-rewind bound (t_cbbb4f4c): the WakeNotAccepted branch must never rewind forever.

A PROVEN-permanent refusal (WakeNotAccepted.permanent — minted in gateway/wake.py from
AuthorityRefusal field=receipt_row_absent) dead-letters the wake half immediately: the cursor
advances (the module's own dedup idiom), the sub stays alive for pings, and gateway.log carries
exactly one loud warning per claimed batch. A transient refusal keeps the "back off, never give
the notice up" contract until MAX_WAKE_REWINDS consecutive refusals, paced on a backoff, and
then advances with a loud warning too — bounded, operator-visible, never a silent stall.
"""
import asyncio
import logging
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.kanban_watchers_notifier import (
    MAX_WAKE_REWINDS,
    _KanbanNotification,
)
from gateway.run import GatewayRunner
from gateway.wake import WakeNotAccepted
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

import gateway.kanban_watchers_notifier as kwn


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


def _make_runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_wake_rewind_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    return runner


async def _run_one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _notify_wake_task():
    """Card with a telegram-dm notify+wake sub and one wake-eligible completed event."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="wake-bound", assignee="worker",
            session_id="agent:main:telegram:dm:chat-1",
        )
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1",
            chat_type="dm", delivery_mode="notify+wake",
        )
        kb.complete_task(conn, tid, summary="handoff")
        return tid
    finally:
        conn.close()


def _unseen_completed(tid):
    conn = kbc.connect()
    try:
        _, events = kbn.unseen_events_for_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", kinds=["completed"],
        )
        return events
    finally:
        conn.close()


def _subs():
    conn = kbc.connect()
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT task_id, delivery_mode FROM kanban_notify_subs").fetchall()]
    finally:
        conn.close()


def _stub_wake(monkeypatch, *, refuse=None):
    """Replace the wake half: record every attempt, optionally refuse with ``refuse``."""
    calls = []

    async def wake(self):
        calls.append(self.task_id)
        if refuse is not None:
            raise refuse

    monkeypatch.setattr(_KanbanNotification, "wake", wake)
    return calls


def _frozen_clock(monkeypatch):
    """Control the backoff clock: one monotonic() sample per explicit step."""
    clock = {"t": 1000.0}

    class _Clock:
        @staticmethod
        def monotonic():
            return clock["t"]

        @staticmethod
        def advance(seconds):
            clock["t"] += seconds

    monkeypatch.setattr(kwn, "time", _Clock)
    return clock


def test_permanent_wake_refusal_dead_letters_wake_half(tmp_path, monkeypatch, caplog):
    """Proven-absent receipt → one loud warning, cursor advances, sub survives for pings, and
    the loop is dead: further ticks neither wake nor warn."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "permanent.db"))
    kb.init_db()
    tid = _notify_wake_task()
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    calls = _stub_wake(monkeypatch, refuse=WakeNotAccepted(
        "Local session receipt refused: storage_unavailable at local_receipt:122",
        reason="storage_unavailable"))

    # The permanence flag the notifier consumes is minted in wake.py; set it the same way.
    async def refuse_permanent(self):
        calls.append(self.task_id)
        exc = WakeNotAccepted("receipt refused", reason="storage_unavailable")
        exc.permanent = True
        raise exc

    monkeypatch.setattr(_KanbanNotification, "wake", refuse_permanent)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        asyncio.run(_run_one_notifier_tick(monkeypatch, runner))  # attempts, refuses, dead-letters
        for _ in range(5):  # the loop must be dead afterwards
            runner._running = True
            asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(calls) == 1, "a dead-lettered lane must not re-attempt the wake"
    assert not _unseen_completed(tid), "the claimed batch must be advanced past, not rewound"
    # No unsub on a dead wake half: pings are the surviving delivery mode (sub deletion happens
    # only via unsub — send-failure cap or archive — so the row must stay for future pings).
    assert (tid, "notify+wake") in _subs(), "pings still land — the sub must survive"
    assert len(adapter.sent) == 1, "the ping half delivered exactly once (cursor dedup)"
    warns = [r for r in caplog.records if "wake permanently refused" in r.getMessage()]
    assert len(warns) == 1, f"exactly one loud line per batch: {[r.getMessage() for r in caplog.records]}"
    msg = warns[0].getMessage()
    assert tid in msg and "local_receipt" not in msg  # names the task, not internal frames twice
    assert "no local receipt" in msg, "the warning must name the suspected cause"


def test_transient_refusals_pace_on_backoff_until_capped(tmp_path, monkeypatch, caplog):
    """Transient refusals rewind (cursor frozen, pings deduped) under backoff pacing, then the
    13th consecutive refusal advances the batch with a loud cap warning. With a frozen clock the
    wake half pauses entirely once the streak's delay is in the future — bounded attempts."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "transient.db"))
    kb.init_db()
    tid = _notify_wake_task()
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    calls = _stub_wake(monkeypatch, refuse=WakeNotAccepted("queue full", reason="queue_full"))
    clock = _frozen_clock(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        # Frozen clock: attempts run while the schedule says 0.0 delay, then pause behind the
        # first non-zero delay (index 4) — the wake half stops, the claim keeps rewinding.
        for _ in range(10):
            runner._running = True
            asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
        paused_calls = len(calls)
        assert _unseen_completed(tid), "transient refusals must keep the claim, not drop events"
        assert (tid, "notify+wake") in _subs()

        # Advance the clock past every delay: the streak runs to the cap and dead-letters.
        for _ in range(MAX_WAKE_REWINDS + 5):
            clock["t"] += 60.0
            runner._running = True
            asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert paused_calls >= 4, "zero-delay schedule entries still get their attempts"
    assert paused_calls <= len(kwn._WAKE_REWIND_BACKOFF), "backoff must gate attempts on a frozen clock"
    assert len(calls) == MAX_WAKE_REWINDS, (
        f"attempts stop at the cap (12 attempts, the 13th gate parks): got {len(calls)}")
    assert not _unseen_completed(tid), "the capped batch is advanced past, loudly"
    warns = [r.getMessage() for r in caplog.records if "wake refusals capped" in r.getMessage()]
    assert len(warns) == 1, warns
    assert tid in warns[0] and "queue_full" in warns[0], "the last reason must be named"
    # The cap advances the wake half only: no unsub — the sub survives so pings keep landing,
    # and a later batch re-opens a fresh bounded streak (the count was cleared with the cap).
    assert (tid, "notify+wake") in _subs(), "cap advances the wake half, it never unsubscribes"


def test_transient_streak_resets_after_successful_wake(tmp_path, monkeypatch):
    """A successful wake clears the consecutive streak so a later dead lane gets its full
    budget again instead of advancing on stale credit."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "reset.db"))
    kb.init_db()
    tid = _notify_wake_task()
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    refuse = WakeNotAccepted("startup", reason="runtime_draining")
    mode = {"fail": True}

    async def wake(self):
        if mode["fail"]:
            raise refuse
        # success: the real wake would push; recording acceptance is enough here

    monkeypatch.setattr(_KanbanNotification, "wake", wake)
    clock = _frozen_clock(monkeypatch)

    # One refusal, then success.
    runner._running = True
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert list(runner._kanban_wake_rewind_counts.values()) and \
        next(iter(runner._kanban_wake_rewind_counts.values()))[0] == 1
    mode["fail"] = False
    clock["t"] += 60.0
    runner._running = True
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert runner._kanban_wake_rewind_counts == {}, "success clears the streak"
    assert not _unseen_completed(tid)
