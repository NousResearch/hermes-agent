"""Every delivery shape the owner publishes reaches the editor exactly once, through one live pump."""
import asyncio
from unittest.mock import AsyncMock

import acp
import pytest

from acp_adapter.gateway_server import GatewayACPAgent

COMMENTARY, FINAL = "Let me check the file. ", "FINAL-ANSWER-OMEGA"
SHAPES = {
    # The owner could not stream: the answer arrives only as message.interim, the completion is empty.
    "interim_only": [("message.interim", {"text": FINAL, "already_streamed": False}),
                     ("message.complete", {"outcome": "completed", "text": ""})],
    # A suppressed second delivery: the completion's text is present and null.
    "streamed_null_completion": [("message.delta", {"text": FINAL}),
                                 ("message.complete", {"outcome": "completed", "text": None})],
    # Commentary deltas close at the tool call; the final repeats only its own stream.
    "commentary_tool_final": [("message.delta", {"text": COMMENTARY}),
                              ("tool.start", {"tool_call_id": "t1", "tool_name": "terminal", "args": {}}),
                              ("tool.complete", {"tool_call_id": "t1", "tool_name": "terminal", "result": "ok"}),
                              ("message.delta", {"text": FINAL}),
                              ("message.complete", {"outcome": "completed", "text": FINAL})],
    # The owner reuses the reply streamed before a housekeeping tool as the final (``response_reused``).
    "reused_after_tool": [("message.delta", {"text": FINAL}),
                          ("tool.start", {"tool_call_id": "t1", "tool_name": "memory", "args": {}}),
                          ("tool.complete", {"tool_call_id": "t1", "tool_name": "memory", "result": "ok"}),
                          ("message.complete", {"outcome": "completed", "text": FINAL, "response_reused": True})],
    # The first streamed text after a tool iteration opens with a paragraph break; the settled reply
    # is the bare text plus the runtime footer.
    "leading_break_with_footer": [("message.delta", {"text": "\n\n" + FINAL}),
                                  ("message.complete", {"outcome": "completed",
                                                        "text": FINAL + "\n\nmodel · 1% · ~"})],
}


class Gateway:
    def __init__(self):
        self.events = asyncio.Queue()
        self.rpc = AsyncMock()
        self.seq = 0

    def publish(self, admission_id, kind, payload):
        self.seq += 1
        self.events.put_nowait({"params": {"session_id": "s", "type": kind, "admission_id": admission_id,
                                           "replay_epoch": "e", "seq": self.seq, "payload": payload}})


def editor_text(conn):
    return "".join(call.kwargs["update"].content.text for call in conn.session_update.await_args_list
                   if getattr(getattr(call.kwargs["update"], "content", None), "text", None) is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", sorted(SHAPES))
async def test_each_delivery_shape_reaches_the_editor_once_and_the_pump_survives(shape):
    agent = GatewayACPAgent()
    agent._gateway = gateway = Gateway()
    agent._conn = AsyncMock()
    agent._snapshots["s"] = {"replay_epoch": "e", "last_sequence": 0}
    agent._event_task = asyncio.create_task(agent._events())
    try:
        for admission_id, frames, prompt in (("a1", SHAPES[shape], "first"),
                                             ("a2", [("message.complete", {"outcome": "completed",
                                                                           "text": "SECOND"})], "second")):
            agent._conn.session_update.reset_mock()
            gateway.rpc.return_value = {"admission_id": admission_id}
            for kind, payload in frames:
                gateway.publish(admission_id, kind, payload)
            response = await asyncio.wait_for(agent.prompt([acp.text_block(prompt)], "s"), 5)
            assert response.stop_reason == "end_turn"
            assert agent._failure is None
            text = editor_text(agent._conn)
            if admission_id == "a1":
                assert text.count(FINAL) == 1, text
                assert text.count(COMMENTARY) == (shape == "commentary_tool_final"), text
                assert text.count("model · 1% · ~") == (shape == "leading_break_with_footer"), text
            else:
                assert text == "SECOND"
    finally:
        agent._event_task.cancel()


@pytest.mark.parametrize("streamed,text", [
    ("\n\n" + FINAL, FINAL + "\n\nmodel · 1% · ~"),
    (FINAL, "\n\n" + FINAL + "\n\nmodel · 1% · ~"),
])
def test_final_remainder_owes_only_what_leading_whitespace_hid(streamed, text):
    """Leading whitespace differs on one side only: the settled reply is already on screen."""
    agent = GatewayACPAgent()
    agent._streamed["a1"] = streamed
    assert agent._final_remainder("a1", {"outcome": "completed", "text": text}) == "\n\nmodel · 1% · ~"


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", ["answer", "ans", ""])
async def test_midstream_steer_starts_a_new_editor_reply(monkeypatch, tmp_path, streamed):
    """A late steer runs in the same admission. Only the second answer settles it (#169623)."""
    from types import SimpleNamespace

    from agent.interrupt_control import InterruptControlMixin
    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_local import LocalSessionAdapter
    from tests.gateway.test_queued_followup_processing_hooks import _install_fake_agent, _make_runner

    frames, calls = [], []

    class Model(InterruptControlMixin):
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, **kwargs):
            calls.append(message)
            if message == "first":
                self.stream_delta_callback("Part one.")
                assert self.steer("follow up")
                self.stream_delta_callback(" Part two.")
                return {"final_response": "Part one. Part two.", "pending_steer": self._drain_leftover_steer(),
                        "messages": [], "api_calls": 1}
            if streamed:
                self.stream_delta_callback(streamed)
            return {"final_response": "answer", "messages": [], "api_calls": 1}

    _install_fake_agent(monkeypatch, tmp_path, Model)
    source = SessionSource(platform=Platform.LOCAL, chat_id="s", chat_type="dm")
    live = LiveSession(source, "route")
    live.event_stream.observers.add(lambda frame: frames.append(frame["params"]))
    owner = object.__new__(SessionAuthority)
    owner.epoch, owner.profile_id = 1, "p"
    owner.sessions, owner.executing, owner._api_observers = {"s": live}, {}, {}
    owner.adopt_agent = lambda *args: None
    owner._publish_pending = lambda ref: None
    owner._stamp_claim(SimpleNamespace(session_id="s"), live, {"generation": 1, "admission_id": "a"})
    monkeypatch.setattr(TurnRunner, "_approval_owner", (owner, "s", 1))
    runner = _make_runner(LocalSessionAdapter(owner))
    result = await runner._run_agent(message="first", context_prompt="", history=[], source=source,
                                     session_id="s", session_key="route")
    assert calls == ["first", "follow up"]
    live.event_stream.publish("s", {"outcome": "completed", "text": result["final_response"]})
    editor = GatewayACPAgent()
    editor._conn = AsyncMock()
    for frame in frames:
        await editor._project(frame)
    replies = {}
    for call in editor._conn.session_update.await_args_list:
        update = call.kwargs["update"]
        if getattr(update, "session_update", None) == "agent_message_chunk":
            replies.setdefault(update.message_id, []).append(update.content.text)
    assert ["".join(parts) for parts in replies.values()] == ["Part one. Part two.", "answer"]
    if streamed:
        deltas = [f["payload"] for f in frames if f["type"] == "message.delta"]
        first, tail, followup = deltas
        assert first["turn_id"] == tail["turn_id"] == followup["turn_id"]
        assert first["segment"] == tail["segment"] == followup["segment"] - 1
        assert followup["offset"] == 0
