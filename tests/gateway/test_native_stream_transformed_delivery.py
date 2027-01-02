"""Regression for #167937: a native stream can deliver a transformed final without a message ID."""

from types import SimpleNamespace

import pytest

from gateway.run_turn import GatewayTurnMixin
from tests.fakes.redactor_plugin import REWRITE
from tests.gateway.test_hold_stream_delivery import _NativeStreamChat, _deliver


class _NativeChat(_NativeStreamChat):
    """Distinguish the closing frame from transient drafts."""

    async def send_stream_frame(self, text, *, finalize=False, **kwargs):
        self.log.append(("finalize" if finalize else "draft", text))
        return True


@pytest.mark.asyncio
async def test_native_stream_delivers_transformed_final_once(monkeypatch):
    frames = await _deliver(_NativeChat(editable=False), hold=False, monkeypatch=monkeypatch)

    assert [kind for kind, text in frames if text == REWRITE] == ["finalize"]


@pytest.mark.asyncio
@pytest.mark.parametrize("match", [False, None, RuntimeError("no receipt")], ids=["stale", "unknown", "error"])
async def test_transformed_final_without_a_match_still_needs_a_send(match):
    def delivered_final_matches(_text):
        if isinstance(match, Exception):
            raise match
        return match

    consumer = SimpleNamespace(
        message_id=None, final_response_sent=True, final_content_delivered=True,
        delivered_final_matches=delivered_final_matches,
    )
    turn_ctx = SimpleNamespace(stream_consumer_holder=[consumer], source=SimpleNamespace(chat_id="chat-1"),
                               session_key="agent:main:telegram:dm:chat-1")
    response = {"final_response": REWRITE, "response_transformed": True}

    await GatewayTurnMixin()._run_agent_mark_streamed_delivery(response, turn_ctx)

    assert not response.get("already_sent")
