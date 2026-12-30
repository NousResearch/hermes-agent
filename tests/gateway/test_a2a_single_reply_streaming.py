"""An A2A request takes exactly one reply: with gateway streaming on, the peer still gets the whole
final answer, never a streamed remainder, pre-tool commentary or the first chunk of a long answer."""

import asyncio
import importlib
import sys
import types

import pytest

from gateway.config import Platform, PlatformConfig, StreamingConfig
from plugins.platforms.a2a import protocol
from plugins.platforms.a2a.adapter import A2AAdapter
from tests.gateway.test_run_progress_topics import _make_runner
from tests.waiting import wait_until

SHORT = "The meeting starts at noon in London. Bring your passport."
LONG = " ".join(f"word{i}" for i in range(700))  # over the 4,096 character stream limit


class _RecordingAdapter(A2AAdapter):
    sent = 0

    async def send(self, *args, **kwargs):
        self.sent += 1
        return await super().send(*args, **kwargs)


def _agent(pieces, final):
    """An agent that streams ``pieces``, the last one after the gateway sent what came before it."""
    class _Agent:
        adapter = None

        def __init__(self, **kwargs):
            self.stream_delta_callback = kwargs.get("stream_delta_callback")
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
            for index, piece in enumerate(pieces if self.stream_delta_callback else ()):
                if index and index == len(pieces) - 1:
                    wait_until(lambda: self.adapter.sent, what="the earlier pieces to be sent")
                self.stream_delta_callback(piece)  # None closes a segment, as before a tool call
            return {"final_response": final, "last_reasoning": "thinking hard", "messages": [], "api_calls": 1}

    return _Agent


async def _ask(monkeypatch, tmp_path, agent_cls, display):
    """One SendMessage request through the adapter's RPC handler and a real gateway turn."""
    gateway_run = importlib.import_module("gateway.run")
    monkeypatch.setenv("A2A_REPLY_TIMEOUT", "20")
    monkeypatch.setitem(sys.modules, "run_agent", types.SimpleNamespace(AIAgent=agent_cls))
    config = {"display": display, "streaming": {"enabled": True}}
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    adapter = agent_cls.adapter = _RecordingAdapter(PlatformConfig(enabled=True))
    runner = _make_runner(adapter)
    runner.config.streaming = StreamingConfig.from_dict({"enabled": True, "edit_interval": 0.05, "buffer_threshold": 5})

    async def handle(event):
        source, key = event.source, f"agent:main:a2a:dm:{event.source.chat_id}"
        result = await runner._run_agent(message=event.text, context_prompt="", history=[], source=source,
                                         session_id="s1", session_key=key)
        response = runner._hmwa_prepend_reasoning(result, result["final_response"], source, False)
        return await runner._hmwa_deliver_turn_response(
            event, source, types.SimpleNamespace(session_id="s1"), key, None, result, [], response, None, False)

    adapter._loop = asyncio.get_running_loop()
    adapter.set_message_handler(handle)
    params = {"message": protocol.text_message(protocol.ROLE_USER, "hello", context_id="ctx-1")}
    reply = await asyncio.to_thread(adapter._rpc_message_send, 1, params, "peer")
    task = reply["result"]
    assert adapter.platform == Platform("a2a") and task["status"]["state"] == protocol.STATE_COMPLETED
    return "".join(protocol.extract_text(a) for a in task["artifacts"])


@pytest.mark.asyncio
@pytest.mark.parametrize("pieces, final", [
    (["The meeting starts at noon in London. ", "Bring your passport."], SHORT),
    (["I will check the calendar first.", None, SHORT], SHORT),
    ([LONG], LONG),
], ids=["answer in pieces", "commentary before a tool call", "long answer"])
async def test_peer_gets_the_whole_answer_when_streaming_is_on(monkeypatch, tmp_path, pieces, final):
    assert await _ask(monkeypatch, tmp_path, _agent(pieces, final), {"show_reasoning": True}) == final


@pytest.mark.asyncio
async def test_a2a_opt_in_sends_reasoning_above_the_whole_answer(monkeypatch, tmp_path):
    text = await _ask(monkeypatch, tmp_path, _agent([SHORT], SHORT),
                      {"platforms": {"a2a": {"show_reasoning": True}}})
    assert "thinking hard" in text and text.endswith(SHORT)
