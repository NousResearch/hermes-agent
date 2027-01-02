"""When a messaging-platform approval prompt times out, the chat must say so.

``_await_gateway_decision`` fires ``entry.settle("timeout")`` when nobody answers within
``approvals.timeout``; only the TUI server registered a settle hook, so on Telegram / Slack /
WhatsApp the card kept live buttons and the user never learned the command did NOT run.
These tests drive the real ``TurnRunner._approval_notify_sync`` with a fake adapter.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, List

import pytest

from gateway.platforms.base import SendResult
from approval import gate as _approval
from approval.gateway_wait import _ApprovalEntry

SESSION = "agent:main:telegram:dm:1"
APPROVAL = {"command": "rm -rf /tmp/x", "description": "recursive delete", "pattern_key": "k"}


class _ButtonAdapter:
    """Renders native buttons and remembers the posted card id; records edits and sends."""

    typed_command_prefix = "/"

    def __init__(self, *, editable: bool = True) -> None:
        self.sends: list[str] = []
        self.edits: list[tuple] = []
        self.card_metadata: list[Any] = []
        self.card_request_ids: list[Any] = []
        self.send_metadata: list[Any] = []
        self._editable = editable

    def max_message_length_for_chat(self, chat_id: str) -> int:
        return 4096

    def message_len_fn_for_chat(self, chat_id: str):
        return len

    def pause_typing_for_chat(self, chat_id: str) -> None:
        return None

    async def send_exec_approval(self, *a: Any, **k: Any) -> SendResult:
        self.card_metadata.append(k.get("metadata"))
        self.card_request_ids.append(k.get("request_id"))
        return SendResult(success=True, message_id="card-1")

    async def send(self, chat_id: str, message: str, **k: Any) -> SendResult:
        self.sends.append(message)
        self.send_metadata.append(k.get("metadata"))
        return SendResult(success=True, message_id="m2")

    async def edit_message(self, chat_id: str, message_id: str, content: str, **k: Any) -> SendResult:
        self.edits.append((message_id, content))
        return SendResult(success=self._editable, error=None if self._editable else "cannot edit")


class _PlainAdapter(_ButtonAdapter):
    """No native buttons (``send_exec_approval is None`` per-class): plain-text fallback."""

    send_exec_approval = None


def _runner(adapter):
    from gateway.run_turn_runner import TurnRunner

    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="C1", _status_thread_metadata={"thread_id": "t1"},
        session_key=SESSION, source=SimpleNamespace(chat_id="C1", platform="telegram", session_key=SESSION),
    )

    class _Fut:
        def __init__(self, result): self._r = result
        def result(self, timeout=None): return self._r

    runner._schedule = lambda coro, _label: _Fut(asyncio.run(coro))
    runner._close_native_stream_boundary = lambda _why: None
    return runner


@pytest.fixture
def pending_entry(monkeypatch):
    """A queued approval entry exactly as ``_await_gateway_decision`` registers it."""
    monkeypatch.setattr("gateway.platforms.base_exec_approval.approval_timeout_seconds", lambda: 300)
    entry = _ApprovalEntry(dict(APPROVAL))
    with _approval._lock:
        _approval._gateway_queues[SESSION] = [entry]
    yield entry
    with _approval._lock:
        _approval._gateway_queues.pop(SESSION, None)


@pytest.mark.parametrize("warning_notifications", [True, False])
def test_timeout_edits_the_card_to_say_the_command_did_not_run(pending_entry, tmp_path, monkeypatch, warning_notifications):
    import gateway.run as gateway_run
    (tmp_path / "config.yaml").write_text(f"display: {{suppress_warning_notifications: {str(not warning_notifications).lower()}}}")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    adapter = _ButtonAdapter()
    _runner(adapter)._approval_notify_sync(dict(pending_entry.data))  # what notify_cb receives

    assert pending_entry.settle is not None, "settle hook must be registered for the request_id"
    pending_entry.settle("timeout")

    assert len(adapter.edits) == 1
    message_id, content = adapter.edits[0]
    assert message_id == "card-1"
    assert "NOT run" in content and "5 minutes" in content
    assert adapter.sends == [], "an editable card needs no extra message"
    # ``notify`` is A2A's turn-final marker; an approval card must not carry it (#132516).
    assert adapter.card_metadata == [{"thread_id": "t1"}]  # no notify: A2A's turn-final marker


def test_prompt_carries_request_identity(pending_entry):
    adapter = _ButtonAdapter()
    data = dict(pending_entry.data, timeout_s=3600)
    _runner(adapter)._approval_notify_sync(data)

    assert adapter.card_request_ids == [pending_entry.data["request_id"]]
    # Platform metadata stays the thread routing only: the relay forwards it verbatim.
    assert adapter.card_metadata == [{"thread_id": "t1"}]


def test_a_prompt_that_expired_before_its_window_does_not_claim_the_window_passed(pending_entry):
    """An MCP form expires with its tool call: "timed out after 1 hour" would be false, and raising it no help."""
    adapter = _ButtonAdapter()
    _runner(adapter)._approval_notify_sync(dict(pending_entry.data, timeout_s=3600))

    pending_entry.settle("timeout")

    [(message_id, content)] = adapter.edits
    assert message_id == "card-1" and "expired" in content and "1 hour" not in content


@pytest.mark.parametrize("text_fallback", [False, True])
def test_timeout_falls_back_to_a_new_message_when_the_card_cannot_be_edited(pending_entry, text_fallback):
    adapter = _PlainAdapter() if text_fallback else _ButtonAdapter(editable=False)
    _runner(adapter)._approval_notify_sync(dict(pending_entry.data))  # what notify_cb receives
    if text_fallback:
        # The plain-text prompt is an interim approval prompt (Telegram pushes it, WeCom routes it
        # via the control lane), never ``notify``: A2A resolves the caller's task on that marker.
        assert adapter.send_metadata == [{"thread_id": "t1", "is_approval_prompt": True, "_interim_send": True}]

    pending_entry.settle("timeout")

    assert len(adapter.sends) == 1 + text_fallback
    assert "NOT run" in adapter.sends[-1]


@pytest.mark.parametrize("reason", ["answered", "interrupted", "notify_failed"])
def test_other_settle_reasons_post_nothing(pending_entry, reason):
    adapter = _ButtonAdapter()
    _runner(adapter)._approval_notify_sync(dict(pending_entry.data))  # what notify_cb receives

    pending_entry.settle(reason)

    assert adapter.edits == [] and adapter.sends == []


@pytest.mark.parametrize("outcome", ["failed", "no_loop", "exception", "declined", "alternate", "alternate_failed"])
def test_wait_only_if_an_approval_surface_remains(monkeypatch, outcome):
    from unittest.mock import MagicMock
    from approval import gateway_wait

    adapter = _PlainAdapter()
    runner = _runner(adapter)
    owner = MagicMock()
    if outcome in {"alternate", "alternate_failed", "declined"}:
        runner._approval_owner = (owner, "session", 1)
    if outcome == "alternate_failed":
        owner.register_approval.side_effect = RuntimeError("viewer unavailable")

    async def send(*args, **kwargs):
        if outcome == "exception":
            raise RuntimeError("transport unavailable")
        refusal = {"code": "egress_declined"} if outcome == "declined" else None
        return SendResult(success=False, error="not delivered", raw_response=refusal)

    adapter.send = send
    if outcome == "no_loop":
        runner._schedule = lambda coro, label: coro.close()
    monkeypatch.setattr(_approval, "_gateway_queues", {})
    poll = MagicMock(return_value="timeout")
    monkeypatch.setattr(gateway_wait, "_poll_event", poll)
    decision = gateway_wait._await_gateway_decision(SESSION, runner._approval_notify_sync, dict(APPROVAL))
    assert owner.register_approval.call_count == int(outcome.startswith("alternate"))
    assert poll.call_count == int(outcome == "alternate")
    assert bool(decision.get("notify_failed")) is (outcome != "alternate")
    assert not _approval._gateway_queues


@pytest.mark.parametrize("late", ["sent", "failed", "pending", "cancelled", "raised"])
def test_unconfirmed_card_is_not_resent_and_still_expires(pending_entry, monkeypatch, late):
    from concurrent.futures import Future
    from gateway import run

    adapter = _ButtonAdapter()
    runner = _runner(adapter)
    schedule, classify = runner._schedule, run._approval_send_outcome
    future = Future()
    monkeypatch.setattr(run, "_approval_send_outcome", lambda fut, timeout: classify(fut, timeout=0))
    calls = []

    def post(coro, label):
        calls.append(label)
        asyncio.run(coro)  # platform received the send; its acknowledgement is still pending
        return future

    runner._schedule = post
    runner._approval_notify_sync(dict(pending_entry.data))
    assert len(calls) == 1 and pending_entry.settle is not None
    runner._schedule = schedule
    if late == "cancelled":
        future.cancel()
    elif late == "raised":
        future.set_exception(RuntimeError("late error"))
    elif late != "pending":
        future.set_result(SendResult(success=late == "sent", message_id="card-1"))
    pending_entry.settle("timeout")
    if late == "sent":
        assert len(adapter.edits) == 1 and adapter.edits[0][0] == "card-1" and not adapter.sends
    else:
        assert not adapter.edits and len(adapter.sends) == 1
        assert adapter.send_metadata == [{"thread_id": "t1", "_interim_send": True}]
