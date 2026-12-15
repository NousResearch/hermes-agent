"""Kanban notifications must not imply a review the reviewer run already finished.

A card that goes through the review lane (implementer ``request_review`` ->
dispatcher-spawned reviewer run -> approval) completes with a ``completed``
event written BY the reviewer's own run. The woken origin chat must be told
the review lane concluded (naming the approving run), not asked to "check the
result or decide the next step" — a plain completion with no review lane keeps
the generic instruction.
"""

import asyncio
import json

from gateway.config import Platform
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

REVIEW_IMPLYING = "Check the result or decide the next step."


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


async def _run_one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep
    runner._running = True  # a previous tick ends the loop; each call is one tick

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _subscribed_task(conn, *, title, session_id="agent:main:telegram:dm:chat-1"):
    task_id = kb.create_task(conn, title=title, assignee="worker", session_id=session_id)
    kbn.add_notify_sub(
        conn, task_id=task_id, platform="telegram", chat_id="chat-1",
        delivery_mode="notify+wake",
    )
    return task_id


def _run_id_of(conn, task_id):
    task = kb.get_task(conn, task_id)
    assert task is not None
    return task.current_run_id


def _completed_event(conn, task_id):
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'completed' "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return json.loads(row["payload"]) if row and row["payload"] else None


def test_review_concluded_completion_names_the_reviewer_run(tmp_path, monkeypatch):
    """request_review -> reviewer run approves -> completion notification.

    The handoff wake is the ONE review-implying instruction; the post-approval
    wake names the reviewer run and verdict and carries no review-implying
    instruction.
    """
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "review-concluded.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = _subscribed_task(conn, title="review lane card")
        claimed = kb.claim_task(conn, task_id, claimer="w1")
        assert claimed is not None
        impl_run = _run_id_of(conn, task_id)
        assert kb.request_review(conn, task_id, summary="impl done",
                                 reviewer="reviewer", expected_run_id=impl_run)
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _runner(adapter)
    # Tick 1: the handoff (review_requested) notification.
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(adapter.sent) == 1 and len(adapter.handled) == 1
    handoff_wake = adapter.handled[0].text
    assert "handed off for review" in handoff_wake

    conn = kbc.connect()
    try:
        reviewer_claimed = kb.claim_review_task(conn, task_id, claimer="r1")
        assert reviewer_claimed is not None
        review_run = _run_id_of(conn, task_id)
        assert review_run != impl_run
        assert kb.complete_task(conn, task_id, summary="Reviewed and approved (round 1)",
                                expected_run_id=review_run)
        payload = _completed_event(conn, task_id)
        assert payload["review_concluded"] == {"approval": "reviewer_run"}
    finally:
        conn.close()

    # Tick 2: the reviewer's approval closes the card.
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(adapter.sent) == 2 and len(adapter.handled) == 2
    ping = adapter.sent[1]["text"]
    wake = adapter.handled[1].text

    # The completion notification names the reviewer run and its verdict.
    assert f"review concluded: approved by reviewer run {review_run}" in ping
    assert "Review lane concluded" in wake
    assert f"approved by reviewer run {review_run}" in wake
    # ...and the post-approval leg implies no review the woken chat owes.
    assert REVIEW_IMPLYING not in wake
    # At most ONE review-implying instruction in the whole stream: the handoff.
    stream = "\n".join([adapter.sent[0]["text"], handoff_wake, ping, wake])
    assert stream.count(REVIEW_IMPLYING) == 1
    assert stream.count("do not review it again in this session") == 1


def test_plain_completion_without_review_lane_keeps_generic_instruction(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "plain-completion.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = _subscribed_task(conn, title="no review lane")
        claimed = kb.claim_task(conn, task_id, claimer="w1")
        assert claimed is not None
        assert kb.complete_task(conn, task_id, summary="shipped", expected_run_id=_run_id_of(conn, task_id))
        payload = _completed_event(conn, task_id)
        assert "review_concluded" not in payload
    finally:
        conn.close()

    adapter = RecordingAdapter()
    asyncio.run(_run_one_notifier_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.sent) == 1 and len(adapter.handled) == 1
    assert "review concluded" not in adapter.sent[0]["text"]
    wake = adapter.handled[0].text
    assert REVIEW_IMPLYING in wake
    assert "Result: shipped" in wake


def test_legacy_unstamped_completion_falls_back_to_run_claim(tmp_path, monkeypatch):
    """Events written before the stamp are still classified via the closing
    run's claim (``source_status=review``)."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "legacy-completion.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = _subscribed_task(conn, title="legacy review card")
        assert kb.claim_task(conn, task_id, claimer="w1") is not None
        impl_run = _run_id_of(conn, task_id)
        assert kb.request_review(conn, task_id, summary="impl done",
                                 reviewer="reviewer", expected_run_id=impl_run)
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(adapter.sent) == 1 and len(adapter.handled) == 1

    conn = kbc.connect()
    try:
        assert kb.claim_review_task(conn, task_id, claimer="r1") is not None
        review_run = _run_id_of(conn, task_id)
        assert kb.complete_task(conn, task_id, summary="Reviewed and approved",
                                expected_run_id=review_run)
        # Strip the stamp: pretend the row predates the fix.
        conn.execute(
            "UPDATE task_events SET payload = ? WHERE task_id = ? AND kind = 'completed'",
            (json.dumps({"result_len": 23, "summary": "Reviewed and approved"}), task_id),
        )
        conn.commit()
    finally:
        conn.close()

    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(adapter.sent) == 2 and len(adapter.handled) == 2
    assert f"review concluded: approved by reviewer run {review_run}" in adapter.sent[1]["text"]
    wake = adapter.handled[1].text
    assert "Review lane concluded" in wake
    assert REVIEW_IMPLYING not in wake


def test_manual_review_approval_is_named_as_manual(tmp_path, monkeypatch):
    """A human approving out of ``review`` with no run gets the manual verdict."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "manual-approval.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = _subscribed_task(conn, title="manual approval card")
        assert kb.request_review(conn, task_id, summary="impl done",
                                 reviewer="reviewer", force=True)
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(adapter.sent) == 1 and len(adapter.handled) == 1

    conn = kbc.connect()
    try:
        assert kb.complete_task(conn, task_id, summary="LGTM", force=True)
        payload = _completed_event(conn, task_id)
        assert payload["review_concluded"] == {"approval": "manual"}
    finally:
        conn.close()

    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))
    assert len(adapter.sent) == 2 and len(adapter.handled) == 2
    assert "review concluded: approved manually" in adapter.sent[1]["text"]
    wake = adapter.handled[1].text
    assert "Review lane concluded: approved manually" in wake
    assert REVIEW_IMPLYING not in wake