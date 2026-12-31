"""Status and progress bubbles go out as silent ``m.notice``; replies and prompts stay ``m.text``.

Element's default ``.m.rule.suppress_notices`` push rule keeps ``m.notice`` from notifying, so the
msgtype of the outbound ``m.room.message`` event (asserted at ``send_message_event``) decides
whether a bubble pings the user.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import ExecApprovalPrompt
from plugins.platforms.matrix.notices import MAX_TRACKED_NOTICES, NoticeTracker

ROOM = "!room:example.org"
NON_CONVERSATIONAL = {"non_conversational": True}


def _adapter():
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))
    event_ids = iter(f"$evt{n}" for n in range(1, 100))
    adapter._client = MagicMock()
    adapter._client.send_message_event = AsyncMock(side_effect=lambda *a, **k: next(event_ids))
    return adapter


def _sent(adapter):
    """Content of every outbound event, in order."""
    return [call.args[2] for call in adapter._client.send_message_event.await_args_list]


@pytest.mark.asyncio
async def test_flagged_send_is_a_notice_and_plain_send_is_text():
    adapter = _adapter()

    await adapter.send(ROOM, "💻 terminal: pwd", metadata=NON_CONVERSATIONAL)
    await adapter.send(ROOM, "the answer")
    await adapter.send(ROOM, "threaded answer", metadata={"thread_id": "$root"})

    assert [c["msgtype"] for c in _sent(adapter)] == ["m.notice", "m.text", "m.text"]


@pytest.mark.asyncio
async def test_flagged_send_that_needs_action_stays_text():
    """``is_approval_prompt`` (a question for the user) overrides the notice flag."""
    adapter = _adapter()

    sent = await adapter.send(ROOM, "Reply /approve or /deny", metadata={**NON_CONVERSATIONAL, "is_approval_prompt": True})

    assert _sent(adapter)[0]["msgtype"] == "m.text"
    assert adapter._notices.msgtype_for_edit(sent.message_id) == "m.text"


@pytest.mark.asyncio
async def test_flagged_send_keeps_thread_relation_and_formatting():
    adapter = _adapter()

    await adapter.send(ROOM, "**bold** status", metadata={**NON_CONVERSATIONAL, "thread_id": "$root"})

    content = _sent(adapter)[0]
    assert content["msgtype"] == "m.notice"
    assert content["m.relates_to"]["event_id"] == "$root"
    assert "<strong>bold</strong>" in content["formatted_body"]


@pytest.mark.asyncio
async def test_edit_of_a_notice_stays_a_notice_and_edit_of_text_stays_text():
    adapter = _adapter()
    notice = await adapter.send(ROOM, "⏳ Working", metadata=NON_CONVERSATIONAL)
    reply = await adapter.send(ROOM, "draft")

    await adapter.edit_message(ROOM, notice.message_id, "⏳ Working — 3 min")
    await adapter.edit_message(ROOM, reply.message_id, "final")

    notice_edit, text_edit = _sent(adapter)[2:]
    assert notice_edit["msgtype"] == notice_edit["m.new_content"]["msgtype"] == "m.notice"
    assert text_edit["msgtype"] == text_edit["m.new_content"]["msgtype"] == "m.text"
    assert notice_edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": notice.message_id}


@pytest.mark.asyncio
async def test_edit_of_an_unknown_event_is_text():
    adapter = _adapter()

    await adapter.edit_message(ROOM, "$from-before-restart", "edited")

    assert _sent(adapter)[0]["msgtype"] == "m.text"


@pytest.mark.asyncio
async def test_exec_approval_prompt_notifies_even_when_flagged():
    adapter = _adapter()
    prompt = ExecApprovalPrompt(
        chat_id=ROOM, session_key="sess-1", text="Run `rm -rf x`?",
        actions=[("Approve", "once", "primary"), ("Deny", "deny", "danger")], command="rm -rf x",
        description="delete", smart_denied=False, metadata=dict(NON_CONVERSATIONAL), request_id="req-1")

    result = await adapter._send_exec_approval_prompt(prompt)

    assert result.success
    assert _sent(adapter)[0]["msgtype"] == "m.text"
    assert adapter._notices.msgtype_for_edit(result.message_id) == "m.text"


@pytest.mark.asyncio
async def test_model_picker_notifies_even_when_flagged():
    adapter = _adapter()
    providers = [{"slug": "p", "name": "P", "models": ["m1"]}]

    await adapter.send_model_picker(
        ROOM, providers, "m1", "p", "sess-1", AsyncMock(), metadata=dict(NON_CONVERSATIONAL))

    assert _sent(adapter)[0]["msgtype"] == "m.text"


def test_tracker_is_bounded_and_forgets_oldest_first():
    tracker = NoticeTracker()
    for n in range(MAX_TRACKED_NOTICES + 5):
        tracker.remember(f"$e{n}")

    assert tracker.msgtype_for_edit("$e0") == "m.text"
    assert tracker.msgtype_for_edit("$e4") == "m.text"
    assert tracker.msgtype_for_edit("$e5") == "m.notice"
    assert tracker.msgtype_for_edit(f"$e{MAX_TRACKED_NOTICES + 4}") == "m.notice"


def test_tracker_refreshing_an_event_keeps_it_alive():
    tracker = NoticeTracker(capacity=2)
    tracker.remember("$a")
    tracker.remember("$b")
    tracker.remember("$a")
    tracker.remember("$c")

    assert tracker.msgtype_for_edit("$a") == "m.notice"
    assert tracker.msgtype_for_edit("$b") == "m.text"
