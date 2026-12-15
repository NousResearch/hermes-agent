"""A failure notice must not fire for a card that already finished.

A ``crashed`` / ``timed_out`` / ``gave_up`` event whose card has since reached ``done`` or
``archived`` still gets claimed (delivery lags the claim by a tick, a rewind or a restart replay),
and its text is then false: "dispatcher will retry" a retry that cannot come, or "retries
exhausted" a card that is complete. These rows pin the terminal-only predicate from both sides:
finished cards suppress, live cards keep notifying — the latter is the #21398 retry-loop contract
the dispatcher depends on.
"""

import asyncio

from gateway.config import Platform
from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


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
    # The dispatcher owns the singleton lock on this box, which is what makes
    # legacy (profile-less) subscriptions visible to the notifier.
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _claim(runner):
    """One collection tick: claim the unseen events without delivering them."""
    return _notifier_collect(
        runner, kb, notifier_profile=None, gc_due=False, gc_retention_days=30,
    )


async def _deliver(runner, deliveries):
    for delivery in deliveries:
        await _KanbanNotification(
            runner, delivery, platform_cls=Platform, sub_fail_counts={},
        ).deliver()


def _subscribe(kind, *, title="failure notice"):
    """Create a subscribed card and append one ``kind`` event; returns the task id."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title=title, assignee="worker", session_id="agent:main:telegram:dm:chat-1",
        )
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1",
            chat_type="dm", delivery_mode="notify+wake",
        )
        kb._append_event(conn, tid, kind, {"error": "worker exited"})
        return tid
    finally:
        conn.close()


def _claimed_failure(tmp_path, monkeypatch, kind):
    """Set up a board, claim one failure event in the tick, and return the delivery batch."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "supersede.db"))
    kb.init_db()
    tid = _subscribe(kind)
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    deliveries = _claim(runner)
    assert len(deliveries) == 1, f"the {kind} event must be claimed before the card is finished"
    return tid, adapter, runner, deliveries


def _finish(tid, *, status):
    conn = kbc.connect()
    try:
        if status == "done":
            assert kb.complete_task(conn, tid, summary="finished anyway")
        else:
            assert kb.archive_task(conn, tid)
    finally:
        conn.close()


def test_crashed_notice_suppressed_when_card_reaches_done(tmp_path, monkeypatch):
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "crashed")
    _finish(tid, status="done")

    asyncio.run(_deliver(runner, deliveries))

    assert adapter.sent == [], "a done card must not be pinged about a crash the dispatcher cannot retry"
    assert adapter.handled == [], "nor woken about it"


def test_crashed_notice_suppressed_when_card_reaches_archived(tmp_path, monkeypatch):
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "crashed")
    _finish(tid, status="archived")

    asyncio.run(_deliver(runner, deliveries))

    assert adapter.sent == []


def test_timed_out_notice_suppressed_when_card_reaches_done(tmp_path, monkeypatch):
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "timed_out")
    _finish(tid, status="done")

    asyncio.run(_deliver(runner, deliveries))

    assert adapter.sent == []


def test_gave_up_notice_suppressed_when_card_reaches_done(tmp_path, monkeypatch):
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "gave_up")
    _finish(tid, status="done")

    asyncio.run(_deliver(runner, deliveries))

    assert adapter.sent == []


def test_crashed_notice_survives_dispatcher_retry_claim(tmp_path, monkeypatch):
    """#21398: a live card's crash notice must reach the creator through the retry claim."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "supersede.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="retry me", assignee="worker", session_id="agent:main:telegram:dm:chat-1",
        )
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1",
            chat_type="dm", delivery_mode="notify+wake",
        )
        first = kb.claim_task(conn, tid)
        assert first is not None
        kb._append_event(conn, tid, "crashed", {"error": "worker exited"}, run_id=first.current_run_id)
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    deliveries = _claim(runner)
    assert len(deliveries) == 1

    # The dispatcher reclaims the card and re-claims it for a retry: a newer run id, live card.
    conn = kbc.connect()
    try:
        assert kb.reclaim_task(conn, tid)
        retry = kb.claim_task(conn, tid)
        assert retry is not None and retry.current_run_id != first.current_run_id
    finally:
        conn.close()

    asyncio.run(_deliver(runner, deliveries))

    assert len(adapter.sent) == 1, "a crashed card the dispatcher is retrying still notifies"
    assert len(adapter.handled) == 1, "and still wakes the creator"


def test_crashed_notice_survives_a_blocked_card(tmp_path, monkeypatch):
    """``blocked`` waits for a human, so the crash notice is still the operator's signal."""
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "crashed")
    conn = kbc.connect()
    try:
        assert kb.block_task(conn, tid, reason="worker failure", kind="transient")
    finally:
        conn.close()

    asyncio.run(_deliver(runner, deliveries))

    assert len(adapter.sent) == 1


def test_pre_send_reread_failure_still_delivers(tmp_path, monkeypatch):
    """Fail open: an unreadable card notifies, because a silent real failure is worse."""
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "crashed")
    _finish(tid, status="done")

    def boom(*_args, **_kwargs):
        raise RuntimeError("board read exploded")

    monkeypatch.setattr(kb, "get_task", boom)

    asyncio.run(_deliver(runner, deliveries))

    assert len(adapter.sent) == 1


def test_completed_event_is_untouched_by_the_filter(tmp_path, monkeypatch):
    """Control: only failure kinds are screened, so a completion on a done card still lands."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "supersede.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="normal handoff", assignee="worker", session_id="agent:main:telegram:dm:chat-1",
        )
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", delivery_mode="notify",
        )
        assert kb.complete_task(conn, tid, summary="handoff")
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    deliveries = _claim(runner)
    assert len(deliveries) == 1

    asyncio.run(_deliver(runner, deliveries))

    assert len(adapter.sent) == 1
    assert "handoff" in adapter.sent[0]["text"]


def test_completion_landing_after_the_claim_survives_an_archive(tmp_path, monkeypatch):
    """The pre-send re-read must not unsubscribe ahead of events this batch never claimed."""
    tid, adapter, runner, deliveries = _claimed_failure(tmp_path, monkeypatch, "crashed")
    _finish(tid, status="done")
    _finish(tid, status="archived")

    asyncio.run(_deliver(runner, deliveries))
    asyncio.run(_deliver(runner, _claim(runner)))

    assert len(adapter.sent) == 1, "only the completion, not the stale crash"
    assert "finished anyway" in adapter.sent[0]["text"]
