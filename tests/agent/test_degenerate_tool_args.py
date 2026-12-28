"""A tool call whose arguments turn into an endless whitespace run aborts the stream as a transport
error (both wires retry it) instead of streaming until the output cap."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers_tool_calls import _ToolCallAccumulator
from agent.codex_runtime import _consume_codex_event_stream, run_codex_stream
from agent.repetition_guard import DegenerateToolArgumentsError
from run_agent import AIAgent


def _codex_events(arg_deltas):
    item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "terminal", "arguments": ""}
    yield {"type": "response.output_item.added", "output_index": 0, "item": item}
    for delta in arg_deltas:
        yield {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0, "delta": delta}
    yield {"type": "response.output_item.done", "output_index": 0,
           "item": {**item, "arguments": "".join(arg_deltas)}}
    yield {"type": "response.completed", "response": {"id": "r1", "status": "completed"}}


def _chat_delta(args):
    return SimpleNamespace(index=0, id="call_1", function=SimpleNamespace(name="terminal", arguments=args))


RUNAWAY = ['{"command": "ls"'] + [" \n \n"] * 2000
# 300 KiB of real content: 5,000-space runs inside a JSON string are content, not a runaway.
BIG_OK = [json.dumps({"command": "echo " + ("x" * 60 + " " * 5000) * 60})[i:i + 512]
          for i in range(0, 310_000, 512)]


def test_whitespace_runaway_aborts_both_wires():
    with pytest.raises(DegenerateToolArgumentsError):
        _consume_codex_event_stream(_codex_events(RUNAWAY), model="m", abort_degenerate_args=True)
    acc = _ToolCallAccumulator(abort_degenerate_args=True)
    with pytest.raises(DegenerateToolArgumentsError):
        for delta in RUNAWAY:
            acc.feed(_chat_delta(delta))


def test_legitimate_arguments_and_replay_consumers_are_untouched():
    result = _consume_codex_event_stream(_codex_events(BIG_OK), model="m", abort_degenerate_args=True)
    assert result.output[0]["arguments"] == "".join(BIG_OK)
    acc = _ToolCallAccumulator(abort_degenerate_args=True)
    for delta in BIG_OK:
        acc.feed(_chat_delta(delta))
    assert acc.materialize()[0]["function"]["arguments"] == "".join(BIG_OK)
    # Relay's finalizer/accumulator replays frames without the flag and never raises.
    replay = _consume_codex_event_stream(_codex_events(RUNAWAY), model="m")
    assert replay.output[0]["arguments"].startswith('{"command": "ls"')
    # Some servers stream the decoded object instead of JSON text.
    acc = _ToolCallAccumulator(abort_degenerate_args=True)
    acc.feed(_chat_delta({"command": "ls"}))
    assert json.loads(acc.materialize()[0]["function"]["arguments"]) == {"command": "ls"}


def test_responses_retry_marks_and_forgets_the_text_streamed_before_the_cut():
    shown = []
    agent = AIAgent(base_url="http://127.0.0.1:9/v1", api_key="k", provider="custom", model="m",
                    api_mode="codex_responses", enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
                    skip_memory=True, stream_delta_callback=shown.append)

    def attempt(args):
        yield {"type": "response.output_item.added", "output_index": 0,
               "item": {"type": "message", "id": "m1", "role": "assistant", "content": []}}
        yield {"type": "response.output_text.delta", "item_id": "m1", "output_index": 0, "delta": "Checking."}
        yield from _codex_events(args)

    streams = iter([attempt(RUNAWAY), attempt(['{"command": "ls"}'])])
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: next(streams)))
    run_codex_stream(agent, {"model": "m"}, client=client)

    first, notice, second = shown
    assert (first, second) == ("Checking.", "Checking.") and "reconnecting" in notice
    assert agent._current_streamed_assistant_text == "Checking."
    assert "".join(agent._codex_streamed_text_parts) == "Checking."


class _RunawayWire:
    """OpenAI-wire SSE server whose every reply is a tool call degenerating into whitespace."""

    def __init__(self):
        wire = self
        self.requests = 0

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                if not self.path.endswith("/chat/completions"):
                    self.send_response(404)
                    self.end_headers()
                    return
                wire.requests += 1
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                try:
                    for args in RUNAWAY:
                        call = {"index": 0, "id": "call_1", "type": "function",
                                "function": {"name": "terminal", "arguments": args}}
                        chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                                 "choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"


@pytest.fixture
def runaway_wire():
    wire = _RunawayWire()
    yield wire
    wire.server.shutdown()
    wire.server.server_close()


def test_a_turn_that_always_degenerates_reconnects_once_per_attempt_and_names_the_cause(runaway_wire, monkeypatch):
    monkeypatch.setattr("agent.chat_completion_helpers._wait_stream_retry_backoff", lambda *_a, **_k: True)
    agent = AIAgent(
        api_key="test-key", base_url=runaway_wire.base_url, model="m", provider="custom",
        platform="cli", quiet_mode=True, skip_context_files=True, skip_memory=True, max_iterations=1,
    )
    agent._api_max_retries = 2
    result = agent.run_conversation("hi")
    assert result["failed"] is True
    # Two turn-level attempts, each with one reconnect.
    assert runaway_wire.requests == 4
    reply = result["final_response"]
    assert "whitespace" in reply.split("\n")[0]
    assert "didn't answer" not in reply and "hermes fallback add" not in reply
