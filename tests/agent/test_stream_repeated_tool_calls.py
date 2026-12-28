"""A reply that streams one identical tool call over and over must be cut while it streams.

The text and reasoning watches never see tool calls and the cross-turn guardrail compares finished replies,
so a model stuck on one call ran to the output cap, or forever on an endpoint without one. The cut reply is an
ordinary tool round: the duplicates collapse to one execution and the turn goes on.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.repetition_guard import REPEATED_TOOL_CALL_LIMIT
from agent.turn_response_check import MAX_REPEATED_CALL_CUTS

_TURN_BOUND_S = 30.0
dict_items = type({}.items())  # an explicit {stream index: arguments} order
_WIRES = ["chat_completions", "anthropic_messages", "codex_responses"]


def _sse(payload, named=True):
    return (f"event: {payload['type']}\n" if named else "") + f"data: {json.dumps(payload)}\n\n"


def _chat_frames(calls, text):
    def chunk(delta, finish=None):
        return _sse({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "fixture-local",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}, named=False)

    if text:
        yield chunk({"content": text})
    for n, args in calls if isinstance(calls, dict_items) else enumerate(calls):
        yield chunk({"tool_calls": [{"index": n, "id": f"call_{n}", "type": "function",
                                     "function": {"name": "read_file", "arguments": ""}}]})
        yield chunk({"tool_calls": [{"index": n, "function": {"arguments": args}}]})
    yield chunk({}, "stop" if text else "tool_calls")
    yield "data: [DONE]\n\n"


def _anthropic_frames(calls, text):
    yield _sse({"type": "message_start", "message": {
        "id": "m", "type": "message", "role": "assistant", "model": "fixture-local", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}})
    blocks = [({"type": "text", "text": ""}, {"type": "text_delta", "text": text})] if text else (
        ({"type": "tool_use", "id": f"toolu_{n}", "name": "read_file", "input": {}},
         {"type": "input_json_delta", "partial_json": args}) for n, args in enumerate(calls))
    for n, (block, delta) in enumerate(blocks):
        yield _sse({"type": "content_block_start", "index": n, "content_block": block})
        yield _sse({"type": "content_block_delta", "index": n, "delta": delta})
        yield _sse({"type": "content_block_stop", "index": n})
    yield _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn" if text else "tool_use",
                                                   "stop_sequence": None}, "usage": {"output_tokens": 1}})
    yield _sse({"type": "message_stop"})


def _responses_frames(calls, text):
    items = [{"type": "message", "id": "msg_0", "role": "assistant", "status": "completed",
              "content": [{"type": "output_text", "text": text, "annotations": []}]}] if text else (
        {"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}", "name": "read_file",
         "arguments": args, "status": "completed"} for n, args in enumerate(calls))
    for n, item in enumerate(items):
        yield _sse({"type": "response.output_item.added", "output_index": n, "item": {**item, "arguments": ""}})
        yield _sse({"type": "response.output_item.done", "output_index": n, "item": item})
    yield _sse({"type": "response.completed", "response": {
        "id": "resp_0", "object": "response", "status": "completed", "output": [],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}})


_FRAMES = dict(zip(_WIRES, (_chat_frames, _anthropic_frames, _responses_frames)))


@pytest.fixture()
def run_turn(monkeypatch):
    """``run_turn(wire, calls)``: one real turn; the first reply streams ``calls()``, the next one says
    ``done``, or with ``stuck`` every reply streams ``calls()``."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    stop, servers = threading.Event(), []

    def run(wire, calls, stuck=False, spent_cuts=0):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_error(404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if not self.path.startswith("/v1/"):  # endpoint-kind probes, not the model
                    self.send_error(404)
                    return
                requests.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                first = stuck or len(requests) == 1
                try:
                    for frame in _FRAMES[wire](calls(stop) if first else (), None if first else "done"):
                        self.wfile.write(frame.encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        from run_agent import AIAgent
        agent = AIAgent(
            model="fixture-local", provider="custom", base_url=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="fixture", api_mode=wire, quiet_mode=True, skip_memory=True, skip_context_files=True,
            enabled_toolsets=["file"], max_iterations=20)
        agent._repeated_call_cuts = spent_cuts  # left behind by an earlier turn that ended while looping
        outcome = {}
        turn = threading.Thread(target=lambda: outcome.update(agent.run_conversation("Read the file.")), daemon=True)
        turn.start()
        turn.join(_TURN_BOUND_S)
        if turn.is_alive():
            agent.interrupt("test bound reached")
            turn.join(10)
            pytest.fail(f"turn still streaming after {_TURN_BOUND_S:.0f}s")
        return outcome, len(requests)

    yield run
    stop.set()
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("wire", _WIRES)
def test_identical_call_flood_is_cut_and_the_turn_goes_on(run_turn, tmp_path, wire):
    (tmp_path / "a.txt").write_text("hello")
    call = json.dumps({"path": str(tmp_path / "a.txt")})

    def flood(stop):
        while not stop.wait(0.001):
            yield call

    result, requests = run_turn(wire, flood)

    assert (result["completed"], result["final_response"], requests) == (True, "done", 2)
    tools = [m for m in result["messages"] if m["role"] == "tool"]
    assert len(tools) == 1 and "hello" in str(tools[0]["content"])


@pytest.mark.parametrize("wire", _WIRES)
def test_a_large_batch_of_different_calls_is_left_whole(run_turn, tmp_path, wire):
    paths = [tmp_path / f"{n}.txt" for n in range(REPEATED_TOOL_CALL_LIMIT + 4)]
    for path in paths:
        path.write_text(path.name)

    result, _requests = run_turn(wire, lambda _stop: [json.dumps({"path": str(p)}) for p in paths])

    assert result["final_response"] == "done"
    assert sum(m["role"] == "tool" for m in result["messages"]) == len(paths)


def test_loop_cuts_do_not_carry_into_the_next_turn(run_turn, tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    call = json.dumps({"path": str(tmp_path / "a.txt")})

    result, _requests = run_turn(
        "chat_completions", lambda _stop: [call] * REPEATED_TOOL_CALL_LIMIT, spent_cuts=MAX_REPEATED_CALL_CUTS)

    assert result["final_response"] == "done"


def test_an_unfinished_sibling_call_is_dropped_at_the_cut():
    from types import SimpleNamespace as NS

    from agent.chat_completion_helpers_tool_calls import _ToolCallAccumulator

    calls = _ToolCallAccumulator()

    def feed(index, name, arguments):
        calls.feed(NS(index=index, id=f"call_{index}", function=NS(name=name, arguments=arguments)))
        return calls.loops()

    assert not feed(0, "write_file", '{"path": "x", "content": "short')
    looped = [feed(n, "read_file", '{"path": "a"}') for n in range(1, REPEATED_TOOL_CALL_LIMIT + 1)]
    calls.drop_unfinished_calls()

    assert looped == [False] * (REPEATED_TOOL_CALL_LIMIT - 1) + [True]
    assert {call["function"]["name"] for call in calls.materialize().values()} == {"read_file"}


def test_a_batch_streamed_out_of_index_order_is_left_whole(run_turn, tmp_path):
    paths = [tmp_path / f"{n}.txt" for n in range(REPEATED_TOOL_CALL_LIMIT + 4)]
    for path in paths:
        path.write_text(path.name)
    order = [len(paths) - 1, *range(len(paths) - 1)]

    result, _requests = run_turn(
        "chat_completions", lambda _stop: {n: json.dumps({"path": str(paths[n])}) for n in order}.items())

    assert sum(m["role"] == "tool" for m in result["messages"]) == len(paths)


@pytest.mark.parametrize("wire", _WIRES)
def test_a_model_that_loops_on_every_reply_ends_the_turn(run_turn, tmp_path, wire):
    call = json.dumps({"path": str(tmp_path / "missing.txt")})

    result, requests = run_turn(wire, lambda _stop: [call] * (REPEATED_TOOL_CALL_LIMIT * 2), stuck=True)

    assert (result["completed"], requests) == (False, MAX_REPEATED_CALL_CUTS + 1)
    assert "Repetition Detected" in result["final_response"]
