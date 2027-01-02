"""Gateway Platform.LOCAL tool-turn wire parity with legacy tui_gateway (#160842).

Clients built against the in-process ``tui_gateway`` wire contract (Mobile iOS, Desktop, Ink TUI,
ACP, classic CLI) expect every local turn to share one ``turn_id`` from ``message.start`` through
all ``message.delta`` and ``message.interim`` frames, seal streamed pre-tool commentary via
``message.interim {text, already_streamed: True}`` without spurious ``message.delta {text: None}``
frames on empty or already-sealed segments, and carry the final reply text on ``message.complete``
even when streaming suppressed the messaging-adapter final send.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.config import Platform, StreamingConfig
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_events import SessionEvents
from gateway.session_local import LocalSessionAdapter
from gateway.session_results import execution_result
from gateway.session_settlement_recovery import completion_payload
from gateway.turn_context import TurnContext
from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent
from tui_gateway.contracts.registry import EVENTS


def _validate_message_event(event_type: str, payload: dict) -> None:
    if event_type == "message.complete":
        payload = {k: v for k, v in payload.items() if k not in ("content", "admission_id", "outcome")}
    model = EVENTS[event_type].payload
    assert model is not None
    model.model_validate(payload)


def _run_local_tool_turn(
    *,
    pre_tool_commentary: str | None,
    final_reply: str,
    streamed: bool = True,
    response_reused: bool = False,
    platform: Platform = Platform.LOCAL,
    mute_notification_reply: bool = False,
    turn_exit_reason: str | None = None,
):
    """Drive SessionAuthority._stamp_claim -> TurnRunner.run_sync -> completion_payload."""
    frames: list[tuple[str, dict]] = []

    class _ToolTurnAgent(_RecordingAgent):
        def run_conversation(self, message, **kwargs):
            if pre_tool_commentary:
                if streamed and self.stream_delta_callback is not None:
                    self.stream_delta_callback(pre_tool_commentary)
                if self.interim_assistant_callback is not None:
                    self.interim_assistant_callback(pre_tool_commentary, already_streamed=streamed)
            # agent/turn_tool_round.py:171-173 always flushes stream_delta_callback(None) before tools.
            if self.stream_delta_callback is not None:
                self.stream_delta_callback(None)
            if self.tool_start_callback is not None:
                self.tool_start_callback("call_1", "read_file", {"path": "notes.txt"})
            if self.tool_complete_callback is not None:
                self.tool_complete_callback("call_1", "read_file", {"path": "notes.txt"}, '{"ok": true}')
            if streamed and not response_reused and self.stream_delta_callback is not None and final_reply:
                self.stream_delta_callback(f"\n\n{final_reply}")
            out = {
                "final_response": final_reply,
                "messages": [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": final_reply},
                ],
                "api_calls": 2,
                "completed": True,
                "response_reused": response_reused,
            }
            if turn_exit_reason is not None:
                out["turn_exit_reason"] = turn_exit_reason
            return out

    stream = SessionEvents()
    stream.observers.add(lambda frame: frames.append((frame["params"]["type"], frame["params"]["payload"])))
    source = SessionSource(platform=platform, chat_id="sid", user_id="u", chat_type="dm")
    live = LiveSession(source, "route")
    live.event_stream = stream
    live.tool_progress_mode = None

    authority = object.__new__(SessionAuthority)
    authority.epoch = 1
    authority.profile_id = "p"
    authority.sessions = {"sid": live}
    authority.executing = {}
    authority.adopt_agent = lambda *a, **k: None
    authority._publish_pending = lambda ref: None
    authority._api_observers = {}

    row = {"admission_id": "adm-1", "request_id": "req-1", "generation": 1, "payload": {"text": "check notes"}}
    authority._stamp_claim(SimpleNamespace(session_id="sid"), live, row)

    runner = _gateway_runner()
    runner.config = SimpleNamespace(
        streaming=StreamingConfig(enabled=streamed, edit_interval=0.01, buffer_threshold=1, cursor="")
    )
    local_adapter = LocalSessionAdapter(authority) if platform == Platform.LOCAL else None
    runner._delivery_adapter_for = lambda _src: local_adapter
    runner._build_stream_consumer_config = lambda *_a, **_k: (SimpleNamespace(enabled=streamed), None)

    ctx = TurnContext(
        source=source,
        message="check notes",
        history=[],
        session_id="sid",
        session_key="key",
        user_config={},
        AIAgent=_ToolTurnAgent,
        resolve_display_setting=lambda *_a, **_k: streamed,
        _run_still_current=lambda: True,
        _hooks_ref=SimpleNamespace(loaded_hooks=False),
        interim_assistant_messages_enabled=True,
        mute_notification_reply=mute_notification_reply,
    )
    captured: dict = {}
    token = execution_result.set(captured)
    try:
        turn = TurnRunner(runner, ctx)
        turn._approval_owner = (authority, "sid", 1)
        turn._schedule = lambda coro, _msg: coro.close()
        result = turn.run_sync()
    finally:
        execution_result.reset(token)

    # Streamed local turns suppress the messaging-adapter final send, so _handle_message returns None.
    handler_reply = None if streamed else result["final_response"]
    complete = completion_payload(row, {"outcome": "completed"}, handler_reply, captured)
    frames.append(("message.complete", complete))
    return frames, complete


def test_streamed_tool_turn_with_commentary_matches_legacy_wire_contract():
    frames, complete = _run_local_tool_turn(
        pre_tool_commentary="Checking 👀 notes.",
        final_reply="All clear.",
        streamed=True,
    )

    msg_frames = [(kind, payload) for kind, payload in frames if kind.startswith("message.") or kind.startswith("tool.")]
    kinds = [kind for kind, _ in msg_frames]
    assert kinds == [
        "message.start",
        "message.delta",
        "message.interim",
        "tool.start",
        "tool.complete",
        "message.delta",
        "message.complete",
    ], kinds

    start_payload = msg_frames[0][1]
    pre_delta = msg_frames[1][1]
    interim = msg_frames[2][1]
    post_delta = msg_frames[5][1]

    turn_id = start_payload.get("turn_id")
    assert isinstance(turn_id, str) and turn_id
    assert pre_delta == {"text": "Checking 👀 notes.", "turn_id": turn_id, "segment": 0, "offset": 0}
    assert interim == {"text": "Checking 👀 notes.", "already_streamed": True, "turn_id": turn_id, "segment": 0}
    assert post_delta == {"text": "\n\nAll clear.", "turn_id": turn_id, "segment": 1, "offset": 0}
    assert complete["text"] == "All clear."
    assert complete["content"] == "All clear."

    for kind, payload in msg_frames:
        if kind.startswith("message."):
            _validate_message_event(kind, payload)


def test_streamed_tool_turn_without_commentary_emits_no_null_delta_and_keeps_complete_text():
    frames, complete = _run_local_tool_turn(
        pre_tool_commentary=None,
        final_reply="All clear.",
        streamed=True,
    )

    msg_frames = [(kind, payload) for kind, payload in frames if kind.startswith("message.") or kind.startswith("tool.")]
    kinds = [kind for kind, _ in msg_frames]
    assert kinds == [
        "message.start",
        "tool.start",
        "tool.complete",
        "message.delta",
        "message.complete",
    ], kinds

    turn_id = msg_frames[0][1].get("turn_id")
    assert isinstance(turn_id, str) and turn_id
    assert msg_frames[3][1] == {"text": "\n\nAll clear.", "turn_id": turn_id, "segment": 0, "offset": 0}
    assert complete["text"] == "All clear."
    assert complete["content"] == "All clear."


def test_non_streamed_tool_turn_with_commentary_shares_turn_id_and_emits_no_null_delta():
    frames, complete = _run_local_tool_turn(
        pre_tool_commentary="Checking notes.",
        final_reply="All clear.",
        streamed=False,
    )

    msg_frames = [(kind, payload) for kind, payload in frames if kind.startswith("message.") or kind.startswith("tool.")]
    kinds = [kind for kind, _ in msg_frames]
    assert kinds == [
        "message.start",
        "message.interim",
        "tool.start",
        "tool.complete",
        "message.complete",
    ], kinds

    turn_id = msg_frames[0][1].get("turn_id")
    assert isinstance(turn_id, str) and turn_id
    assert msg_frames[1][1] == {"text": "Checking notes.", "already_streamed": False, "turn_id": turn_id, "segment": 0}
    assert complete["text"] == "All clear."


def test_streamed_reused_final_keeps_text_and_response_reused_flag():
    frames, complete = _run_local_tool_turn(
        pre_tool_commentary="Final answer.",
        final_reply="Final answer.",
        streamed=True,
        response_reused=True,
    )

    assert complete["text"] == "Final answer."
    assert complete["response_reused"] is True
    assert any(
        kind == "message.interim" and payload.get("already_streamed") is True
        for kind, payload in frames
    )


def test_messaging_route_and_muted_turns_keep_suppressed_completion_text():
    _frames, messaging_complete = _run_local_tool_turn(
        pre_tool_commentary="Checking.",
        final_reply="Done.",
        streamed=True,
        platform=Platform.TELEGRAM,
    )
    assert messaging_complete["text"] is None

    _frames, muted_complete = _run_local_tool_turn(
        pre_tool_commentary=None,
        final_reply="Quiet notice.",
        streamed=True,
        mute_notification_reply=True,
    )
    assert muted_complete["text"] is None


@pytest.mark.parametrize("streaming", [False, True])
def test_gateway_agent_prints_interim_only_if_not_locally_streamed(streaming, monkeypatch):
    from hermes_cli.gateway_agent import GatewayAgent, _Turn

    agent = object.__new__(GatewayAgent)
    agent._turn = _Turn("sid")
    deltas: list[str | None] = []
    agent.stream_delta_callback = deltas.append if streaming else None
    agent.interim_assistant_callback = None
    printed: list[str] = []
    monkeypatch.setattr(agent, "_emit_print", printed.append)

    agent._on_delta({"text": "Already  streamed."}, None, {})
    agent._on_interim({"text": "Already streamed.", "already_streamed": True}, None, {})
    assert deltas == (["Already  streamed.", None] if streaming else [])
    assert printed == ([] if streaming else ["Already streamed."])
    assert "Already streamed." in agent._turn.seen

    agent._on_interim({"text": "Unstreamed codex reply.", "already_streamed": False}, None, {})
    assert printed[-1] == "Unstreamed codex reply."


def test_gateway_agent_closes_reasoning_box_before_tool_without_pre_tool_text():
    """No pre-tool text means no ``message.delta {text: None}``; the classic CLI still closes the
    reasoning box it opened before printing tool lines (main's in-process boundary)."""
    from hermes_cli.gateway_agent import GatewayAgent, _Turn

    agent = object.__new__(GatewayAgent)
    agent._turn = _Turn("sid")
    calls: list = []
    agent.stream_delta_callback = calls.append
    agent._reasoning_callback = lambda text: calls.append(("reasoning", text))
    agent.tool_progress_callback = lambda event, name, *a, **k: calls.append((event, name))
    agent._usage_stale = False

    agent._on_reasoning({"text": "Read the notes first."}, None, {})
    agent._on_tool_start({"name": "read_file", "tool_id": "call_1"}, None, {})
    agent._on_reasoning({"text": "Now answer."}, None, {})
    agent._on_delta({"text": "Done."}, None, {})
    agent._on_tool_start({"name": "read_file", "tool_id": "call_2"}, None, {})
    agent._on_tool_start({"name": "read_file", "tool_id": "call_3"}, None, {})

    assert calls == [("reasoning", "Read the notes first."), None, ("tool.started", "read_file"),
                     ("reasoning", "Now answer."), "Done.", None, ("tool.started", "read_file"),
                     ("tool.started", "read_file")]
