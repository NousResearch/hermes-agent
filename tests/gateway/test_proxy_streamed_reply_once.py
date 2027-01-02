"""Proxy mode (``gateway.proxy_url``) with streaming on: the chat gets the reply once."""

from unittest.mock import patch

import pytest

from gateway.config import Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run_turn_runner import streams_reply_text
from plugins.platforms.a2a.adapter import A2AAdapter
from tests.gateway.test_proxy_mode import _FakeSession, _FakeSSEResponse, _make_runner, _make_source, _patch_aiohttp

ANSWER = "One sentence. Another one."


class _Chat(BasePlatformAdapter):
    """Keeps what a person sees: ``messages`` maps id to current text."""

    def __init__(self, platform):
        super().__init__(PlatformConfig(enabled=True), platform)
        self.messages: dict[str, str] = {}

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.messages[key := str(len(self.messages))] = content
        return SendResult(success=True, message_id=key)

    async def edit_message(self, chat_id, message_id, content, *, finalize=False, metadata=None):
        self.messages[message_id] = content
        return SendResult(success=True, message_id=message_id)


class _NoEditChat(_Chat):
    SUPPORTS_MESSAGE_EDITING = False


async def _proxied_turn(monkeypatch, chat_class):
    monkeypatch.setenv("GATEWAY_PROXY_URL", "http://host:8642")
    monkeypatch.delenv("GATEWAY_PROXY_KEY", raising=False)
    platform = Platform.MATTERMOST
    chat, runner = chat_class(platform), _make_runner()
    runner.adapters = {platform: chat}
    runner.config.multiplex_profiles = False
    runner.config.streaming = StreamingConfig(enabled=True, transport="edit", edit_interval=0.01, buffer_threshold=1)
    frames = [f'data: {{"choices":[{{"delta":{{"content":"{ANSWER[i:i + 5]}"}}}}]}}\n\n' for i in range(0, len(ANSWER), 5)]
    config = {"display": {"platforms": {"mattermost": {"streaming": True}}}}
    with patch("gateway.run._load_gateway_config", return_value=config), \
            _patch_aiohttp(_FakeSession(_FakeSSEResponse(sse_chunks=[*frames, "data: [DONE]\n\n"]))), \
            patch("aiohttp.ClientTimeout"):
        result = await runner._run_agent(
            message="hi", context_prompt="", history=[], source=_make_source(platform), session_id="s", session_key="k")
    assert result["final_response"] == ANSWER
    return list(chat.messages.values()), bool(result.get("already_sent"))


@pytest.mark.asyncio
async def test_no_pieces_are_sent_to_a_chat_that_cannot_edit(monkeypatch):
    shown, already_sent = await _proxied_turn(monkeypatch, _NoEditChat)
    assert (shown, already_sent) == ([], False)  # the normal final send delivers the whole answer


def test_an_a2a_caller_gets_its_one_answer_whole():
    assert not streams_reply_text(A2AAdapter)


@pytest.mark.asyncio
async def test_a_streamed_reply_is_not_sent_again(monkeypatch):
    shown, already_sent = await _proxied_turn(monkeypatch, _Chat)
    assert (shown, already_sent) == ([ANSWER], True)
