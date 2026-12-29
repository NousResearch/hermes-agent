"""A long job card whose text holds a ``` block can still be approved (#174862).

The whole text is sent ahead of a cut card, or only Deny is offered. That send refused any text holding a
code fence, so a job whose prompt carries an example could only be declined. Real Slack and WhatsApp
formatters and splitters; only the HTTP client is a stand-in.
"""

import re
from unittest.mock import MagicMock

import pytest

from gateway.platforms.base_exec_approval import approval_kind_scope, send_full_command, with_approval_kind
from tests.gateway.test_slack_approval_buttons import _make_adapter as _slack
from tests.gateway.test_whatsapp_cloud import _make_adapter as _whatsapp, _mock_httpx_response

_EXAMPLE = '```json\n{"city": "Lisbon", "note": "**not bold** [x](https://e.x)"}\n```'
_JOBS = "Schedule these 2 jobs:\n1. \"Weather\": reply like this:\n" + _EXAMPLE + "\nthen ````four```` ticks\n"
_BODY = _JOBS + "\n".join(f"line {i}: check the forecast and the flight" for i in range(260)) + "\n2. \"Pack\": TAIL"


def _chat(platform, *, fail_after=None):
    """``(adapter, chat id, texts(), choices())``; the post after *fail_after* good ones is refused."""
    if platform == "slack":
        adapter, posts = _slack(), []

        async def post(**kwargs):
            card = any(b["type"] == "actions" for b in kwargs.get("blocks") or ())
            if not card and fail_after is not None and len(posts) >= fail_after:
                raise RuntimeError("ratelimited")
            posts.append(kwargs)
            return {"ts": f"1.{len(posts)}"}
        adapter._team_clients["T1"].chat_postMessage = post

        def buttons():
            actions = [b for b in posts[-1].get("blocks") or () if b["type"] == "actions"]
            return [e["action_id"].removeprefix("hermes_") for e in actions[0]["elements"]]
        return adapter, "C1", lambda: [p["text"] for p in posts if not any(
            b["type"] == "actions" for b in p.get("blocks") or ())], buttons
    adapter, posts = _whatsapp(), []

    async def post(_url, **kwargs):
        text = kwargs["json"]["type"] == "text"
        if text and fail_after is not None and len(posts) >= fail_after:
            return _mock_httpx_response(400, {"error": {"message": "refused", "code": 100}})
        posts.append(kwargs["json"])
        return _mock_httpx_response(200, {"messages": [{"id": f"wamid.{len(posts)}"}]})
    adapter._http_client = MagicMock(post=post)
    return adapter, "15551234567", lambda: [p["text"]["body"] for p in posts if p["type"] == "text"], lambda: [
        b["reply"]["id"].split(":")[-1] for b in posts[-1]["interactive"]["action"]["buttons"]]


def _words(text):
    """The text as read: no invisible characters, chunk counters or line layout."""
    return "".join(re.sub(r" \(\d+/\d+\)$", "", text).replace("\u200c", "").split())


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["slack", "whatsapp"])
async def test_a_long_job_card_holding_a_code_block_is_sent_whole_and_can_be_approved(platform):
    adapter, chat, texts, choices = _chat(platform)
    body = _BODY * 5 if platform == "slack" else _BODY  # past each platform's own message cap
    await with_approval_kind("schedule_batch", adapter.send_exec_approval(chat, body, "sk", request_id="r1"))
    assert any("approve" in c for c in choices()), choices()
    sent = texts()
    assert len(sent) > 1  # split, and every piece is one closed block with no fence of the job's own inside
    pieces = []
    for text in sent:
        block = re.fullmatch(r"```\n(.*)\n```(?: \(\d+/\d+\))?", text, re.DOTALL)
        assert block and "```" not in block.group(1), text[:200]
        pieces.append(_words(block.group(1)))
    assert "".join(pieces) == _words(body)  # nothing dropped, nothing reformatted


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["slack", "whatsapp"])
async def test_a_code_block_card_not_proven_whole_still_offers_only_deny(platform):
    adapter, chat, texts, choices = _chat(platform, fail_after=1)
    body = _BODY * 5 if platform == "slack" else _BODY
    await with_approval_kind("schedule", adapter.send_exec_approval(chat, body, "sk"))
    assert len(texts()) == 1  # the second piece was refused
    assert len(choices()) == 1 and "deny" in choices()[0]


@pytest.mark.asyncio
async def test_a_formatter_that_rejoins_the_code_block_is_not_proof_and_commands_stay_refused():
    adapter, chat, texts, _choices = _chat("whatsapp")
    with approval_kind_scope("command"):
        assert not await send_full_command(adapter, chat, _BODY, None)
    adapter.format_message = lambda content: content.replace("\u200c", "")
    with approval_kind_scope("schedule"):
        assert not await send_full_command(adapter, chat, _BODY, None)
    assert texts() == []
