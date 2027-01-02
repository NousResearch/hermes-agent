"""An approval card answered anywhere but on its own buttons shows what was decided, and keeps no live buttons."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from approval import gate
from approval.gateway_wait import _ApprovalEntry
from gateway import run_turn_runner_approval_settle as settle
from gateway.platforms.base import SendResult
from tests.gateway.test_slack_approval_buttons import _make_adapter as slack_adapter
from tests.gateway.test_telegram_approval_buttons import _make_adapter as telegram_adapter
from tests.waiting import async_wait_until

SESSION = "agent:main:chat:dm:1"


@pytest.fixture
def waiting(monkeypatch):
    monkeypatch.setattr(settle, "_CARD_EDIT_RETRY_DELAYS_S", (0.0, 0.0), raising=False)
    entry = _ApprovalEntry({"command": "rm -rf build", "description": "recursive delete", "pattern_key": "k"})
    with gate._lock:
        gate._gateway_queues[SESSION] = [entry]
    yield entry
    with gate._lock:
        gate._gateway_queues.pop(SESSION, None)


def _end(entry, result, reason):
    """What ``_await_gateway_decision`` does when the wait is over."""
    entry.result, entry.cancelled = result, result is None
    for observer in entry.observers:
        observer(reason)


async def _card(platform, entry, edits, *, while_sending=lambda: None):
    adapter = slack_adapter() if platform == "slack" else telegram_adapter()
    sent = {"ts": "1.2", "channel": "C1"} if platform == "slack" else MagicMock(message_id=42)
    post = AsyncMock(side_effect=lambda **_k: (while_sending(), sent)[1])
    if platform == "slack":
        adapter._team_clients["T1"].chat_postMessage = post
    else:
        adapter._bot.send_message = post
    adapter.edit_message = AsyncMock(side_effect=[SendResult(success=ok, error=None if ok else "flood") for ok in edits])
    await adapter.send_exec_approval(
        chat_id="C1" if platform == "slack" else "12345", command="rm -rf build", session_key=SESSION,
        description="recursive delete", request_id=entry.data["request_id"], metadata={"team_id": "T1"})
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["slack", "telegram"])
@pytest.mark.parametrize("result, reason, shown, while_sending", [
    ("deny", "answered", "Denied", False), ("once", "answered", "Approved once", True),
    (None, "interrupted", "withdrawn", False)])
async def test_a_card_answered_elsewhere_ends_in_the_decided_state(waiting, platform, result, reason, shown, while_sending):
    def end():
        _end(waiting, result, reason)
        gate._gateway_queues.pop(SESSION, None)

    adapter = await _card(platform, waiting, [False, True], while_sending=end if while_sending else lambda: None)
    if not while_sending:
        end()

    await async_wait_until(lambda: adapter.edit_message.await_count == 2, what="the refused edit tried again")
    _chat, message_id, body = adapter.edit_message.await_args.args
    assert message_id == ("1.2" if platform == "slack" else "42")
    assert shown.lower() in body.lower() and "rm -rf build" in body
    # A busy chat skips a preview edit; the metadata names the workspace the card was sent from.
    assert adapter.edit_message.await_args.kwargs == {"finalize": True, "metadata": {"team_id": "T1"}}
    if platform == "telegram":
        await async_wait_until(lambda: not adapter._approval_state, what="the retired card released its callback")
        assert not (adapter._approval_request_ids or adapter._approval_kinds)


@pytest.mark.asyncio
async def test_a_tap_shows_the_earlier_answer_when_the_card_could_not_be_edited(waiting):
    waiting.data["jobs"] = [{"index": 1, "name": "backup"}, {"index": 2, "name": "report"}]
    adapter = await _card("telegram", waiting, [False, False, False])
    waiting.include = [2]
    _end(waiting, "once", "answered")
    await async_wait_until(lambda: adapter.edit_message.await_count == 3, what="every edit refused")

    query = AsyncMock(data=f"ea:deny:{next(iter(adapter._approval_state))}")
    query.message, query.from_user = MagicMock(chat_id=12345, text_html="2 jobs"), MagicMock(first_name="Ana", id="12345")
    with patch.dict("os.environ", {"TELEGRAM_ALLOWED_USERS": "*"}), \
            patch("approval.gate.resolve_gateway_approval_card", return_value=0):
        await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())

    said = str(query.edit_message_text.await_args_list)
    assert "Approved once" in said and "1 of 2" in said and "report" in said and "expired" not in said.lower()
