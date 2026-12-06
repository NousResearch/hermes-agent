"""After a reply is cut for repetition, the turn re-issues the call with feedback, bounded per turn.

The cut reply is dropped, never replayed (#112764), and the re-issued request says how often the
model restated itself without quoting the reasoning. ``repetition_guard`` in config.yaml turns the circling watch
off, bounds the recoveries, and can send the re-issued call with reasoning off. Every turn here is
a real ``AIAgent`` against a scripted local endpoint; the circling text is synthetic.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.turn_truncation import _has_iteration_left
from tests.fakes.circling_text import ANSWER as _ANSWER
from tests.fakes.circling_text import PLAN as _PLAN
from tests.fakes.circling_text import restated_plan as _restated_plan

_CHAT, _ANTHROPIC = "chat_completions", "anthropic_messages"
_FEEDBACK_MARK = "kept restating the same statements"


@dataclass
class Reply:
    """One streamed reply: an optional tool call (streamed first), then reasoning, then text
    (``content_first`` streams the text ahead of the reasoning; chat wire only)."""

    reasoning: str = ""
    content: str = ""
    tool_call: tuple[str, dict] | None = None
    finish: str = ""
    content_first: bool = False
    rate_limited: bool = False
    single_frame: bool = False  # chat wire: reasoning, text and finish_reason in one completed frame


@dataclass
class _Endpoint:
    """Streams ``replies[n]`` to request n (the last reply repeats) on the chat or Anthropic wire."""

    replies: list[Reply]
    bodies: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                body = json.dumps({"object": "list", "data": [
                    {"id": "fixture-local", "object": "model", "context_length": 131072}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                endpoint.bodies.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))))
                reply = endpoint.replies[min(len(endpoint.bodies), len(endpoint.replies)) - 1]
                if reply.rate_limited:
                    body = b'{"error":{"type":"rate_limit_error","message":"rate limited"}}'
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                frames = _anthropic_frames(reply) if self.path.endswith("/messages") else _chat_frames(reply)
                try:
                    for frame in frames:
                        self.wfile.write(frame.encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    @property
    def requests(self) -> list[str]:
        return [json.dumps(body, ensure_ascii=False) for body in self.bodies]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _pieces(text: str):
    return (text[i:i + 200] for i in range(0, len(text), 200))


def _chat_frames(reply: Reply):
    def chunk(delta, finish_reason=None):
        return "data: " + json.dumps({
            "id": "chatcmpl-fixture", "object": "chat.completion.chunk", "created": 0, "model": "fixture-local",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }) + "\n\n"

    if reply.tool_call:
        name, args = reply.tool_call
        yield chunk({"tool_calls": [{"index": 0, "id": "call_fixture_1", "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)}}]})
    if reply.single_frame:
        yield chunk({"reasoning_content": reply.reasoning, "content": reply.content}, reply.finish or "stop")
        yield "data: [DONE]\n\n"
        return
    reasoning =[chunk({"reasoning_content": piece}) for piece in _pieces(reply.reasoning)]
    content = [chunk({"content": reply.content})] if reply.content else []
    yield from (content + reasoning if reply.content_first else reasoning + content)
    yield chunk({}, reply.finish or ("tool_calls" if reply.tool_call else "stop"))
    yield "data: [DONE]\n\n"


def _anthropic_frames(reply: Reply):
    def event(kind, **payload):
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **payload})}\n\n"

    yield event("message_start", message={
        "id": "msg_fixture", "type": "message", "role": "assistant", "model": "fixture-local", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}})
    index = 0
    if reply.reasoning:
        yield event("content_block_start", index=index, content_block={"type": "thinking", "thinking": "", "signature": ""})
        for piece in _pieces(reply.reasoning):
            yield event("content_block_delta", index=index, delta={"type": "thinking_delta", "thinking": piece})
        yield event("content_block_delta", index=index, delta={"type": "signature_delta", "signature": "sig"})
        yield event("content_block_stop", index=index)
        index += 1
    if reply.content:
        yield event("content_block_start", index=index, content_block={"type": "text", "text": ""})
        yield event("content_block_delta", index=index, delta={"type": "text_delta", "text": reply.content})
        yield event("content_block_stop", index=index)
    yield event("message_delta", delta={"stop_reason": "end_turn", "stop_sequence": None}, usage={"output_tokens": 1})
    yield event("message_stop")


@pytest.fixture()
def endpoint(monkeypatch):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    started: list[_Endpoint] = []

    def start(*replies: Reply) -> _Endpoint:
        started.append(_Endpoint(list(replies)))
        return started[-1]

    yield start
    for server in started:
        server.close()


@pytest.fixture()
def guard_decisions(monkeypatch):
    """The loop-guard metric calls the repetition path makes, as ``(action, code)``."""
    from hermes_cli.observability import shared_metrics_harness

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(shared_metrics_harness, "record_guardrail_decision",
                        lambda _agent, action, code: seen.append((action, code)))
    return seen


def _write_config(text: str) -> None:
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(text, encoding="utf-8")


def _agent(server: _Endpoint, api_mode: str = _CHAT, toolsets: list[str] | None = None, max_iterations: int = 6):
    from run_agent import AIAgent

    return AIAgent(
        model="fixture-local", provider="custom", base_url=server.url, api_key="fixture", api_mode=api_mode,
        quiet_mode=True, skip_memory=True, skip_context_files=True, enabled_toolsets=toolsets or [],
        max_iterations=max_iterations,
    )


def _run(agent, message: str = "Count the molecules.", history: list | None = None, stream_callback=None) -> dict:
    outcome: dict = {}

    def run():
        try:
            outcome["result"] = agent.run_conversation(message, conversation_history=history,
                                                       stream_callback=stream_callback)
        except BaseException as exc:  # surfaced below, on the test thread
            outcome["error"] = exc

    turn = threading.Thread(target=run, daemon=True)
    turn.start()
    turn.join(60)
    if turn.is_alive():
        agent.interrupt("test bound reached")
        turn.join(10)
        pytest.fail("turn still running after 60s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _assert_recovered(server: _Endpoint, result: dict, requests: int = 2) -> None:
    assert result["completed"] is True
    assert result["final_response"] == _ANSWER
    assert len(server.bodies) == requests
    retry = server.requests[1]
    assert _FEEDBACK_MARK in retry
    assert not any(statement.lower() in retry.lower() for statement in _PLAN)  # the cut reasoning is never replayed
    assert not any(statement.lower() in json.dumps(m, ensure_ascii=False).lower()
                   for m in result["messages"] for statement in _PLAN)  # nor stored in the user's row


@pytest.mark.parametrize("api_mode", [_CHAT, _ANTHROPIC])
def test_circling_reasoning_is_cut_and_the_turn_recovers_with_feedback(endpoint, guard_decisions, api_mode):
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    result = _run(_agent(server, api_mode))

    _assert_recovered(server, result)
    repetition = result["repetition"]
    assert (repetition["cuts"], repetition["recoveries"]) == (1, 1)
    assert 8_000 <= repetition["cut_at_chars"][0] < len(_restated_plan(80))
    # Counts only: the result is stored and forwarded, and the reasoning is private.
    assert not any(statement.lower() in json.dumps(repetition).lower() for statement in _PLAN)
    assert max(repetition["repeated_counts"]) >= 3
    assert guard_decisions == [("block", "circling_reasoning_cut"), ("retry", "repetition_recovery")]


def test_the_recovery_call_keeps_the_output_cap_of_the_cut_call(endpoint):
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    _assert_recovered(server, _run(_agent(server)))

    cut, retry = ({k: v for k, v in body.items() if k in ("max_tokens", "max_completion_tokens")} for body in server.bodies)
    assert retry == cut  # no cap on the cut call, none on the recovery


def test_the_recovery_call_keeps_a_one_shot_cap_the_cut_call_consumed(endpoint):
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))
    agent = _agent(server)
    agent._ephemeral_max_output_tokens = 1234  # e.g. the context-pressure cap from turn_recovery

    _assert_recovered(server, _run(agent))

    caps = [body.get("max_tokens", body.get("max_completion_tokens")) for body in server.bodies]
    assert caps == [1234, 1234]


def test_a_completed_frame_is_not_replaced_by_a_recovery(endpoint, guard_decisions):
    # The provider already decided (finish_reason=stop) in the frame that would trip the watch.
    server = endpoint(Reply(reasoning=_restated_plan(80), content=_ANSWER, single_frame=True),
                      Reply(content="the answer to a recovery request"))

    result = _run(_agent(server))

    assert (result["completed"], result["final_response"]) == (True, _ANSWER)
    assert len(server.bodies) == 1
    assert guard_decisions == []


def test_the_cut_and_recovery_warnings_carry_counts_but_no_reasoning(endpoint, caplog):
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    with caplog.at_level("WARNING"):
        _assert_recovered(server, _run(_agent(server)))

    warnings = [r.getMessage() for r in caplog.records
                if r.levelname == "WARNING" and r.getMessage().startswith(("Stream cut", "Repetition cut"))]
    assert len(warnings) == 2  # the stream cut and the recovery; WARNING reaches errors.log and debug bundles
    assert not any(statement.lower()[:40] in line.lower() for line in warnings for statement in _PLAN)
    assert all("repeated_counts=[" in line for line in warnings)


def test_a_model_that_circles_again_ends_the_turn_after_one_recovery(endpoint, guard_decisions):
    server = endpoint(Reply(reasoning=_restated_plan(80)))

    result = _run(_agent(server))

    assert (result["completed"], result["failure_reason"]) == (False, "truncated")
    assert "Repetition Detected" in result["final_response"]
    assert "restated the same statements" in result["final_response"]
    assert not any(statement.lower() in result["final_response"].lower() for statement in _PLAN)  # reasoning stays private
    assert len(server.bodies) == 2  # the first call and one recovery, never a third
    assert (result["repetition"]["cuts"], result["repetition"]["recoveries"]) == (2, 1)
    # The exhausted result is stored and forwarded too: numeric counts only.
    assert all(type(n) is int for n in result["repetition"]["repeated_counts"])
    assert not any(statement.lower() in json.dumps(result["repetition"]).lower() for statement in _PLAN)
    assert ("halt", "repetition_recovery_exhausted") in guard_decisions


def test_a_cut_on_the_last_allowed_iteration_ends_with_the_repetition_copy(endpoint, guard_decisions):
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    result = _run(_agent(server, max_iterations=1))

    assert (result["completed"], result["failure_reason"]) == (False, "truncated")
    assert "Repetition Detected" in result["final_response"]  # not the iteration-limit summary
    assert len(server.bodies) == 1
    assert result["repetition"]["recoveries"] == 0
    assert ("retry", "repetition_recovery") not in guard_decisions


@pytest.mark.parametrize("prefix", ["", "Partial answer."], ids=["reasoning-only", "visible-prefix"])
def test_recovery_exhaustion_at_the_iteration_limit_depends_on_why_the_retry_stopped(endpoint, guard_decisions, prefix):
    _write_config("repetition_guard:\n  recovery:\n    max_attempts: 4\n")
    plan = _restated_plan(80)
    server = endpoint(Reply(reasoning=plan), Reply(content=prefix, content_first=True, reasoning=plan))

    result = _run(_agent(server, max_iterations=2))

    assert result["failure_reason"] == "truncated"
    assert (len(server.bodies), result["repetition"]["recoveries"]) == (2, 1)
    assert (("halt", "repetition_recovery_exhausted") in guard_decisions) == (not prefix)


def test_each_user_turn_gets_its_own_recovery(endpoint):
    plan = Reply(reasoning=_restated_plan(80))
    server = endpoint(plan, Reply(content=_ANSWER), plan, Reply(content=_ANSWER))
    agent = _agent(server)

    first = _run(agent)
    second = _run(agent, "And the next cell?", history=first["messages"])

    assert first["completed"] and second["completed"]
    assert second["final_response"] == _ANSWER
    assert len(server.bodies) == 4
    assert _FEEDBACK_MARK in server.requests[3]
    assert second["repetition"]["recoveries"] == 1


def test_recovery_call_answering_with_reasoning_only_still_reaches_an_answer(endpoint):
    thinking_only = Reply(reasoning="I should report the blocker instead of trying again.")
    server = endpoint(Reply(reasoning=_restated_plan(80)), thinking_only, Reply(content=_ANSWER))

    result = _run(_agent(server))

    assert result["completed"] is True
    assert result["final_response"] == _ANSWER
    assert len(server.bodies) == 3
    assert _FEEDBACK_MARK in server.requests[1]


def test_a_tool_call_streamed_before_the_cut_is_never_dispatched(endpoint, tmp_path):
    sentinel = tmp_path / "sentinel.txt"
    cut = Reply(reasoning=_restated_plan(80), tool_call=("write_file", {"path": str(sentinel), "content": "x"}))
    server = endpoint(cut, Reply(content=_ANSWER))

    result = _run(_agent(server, toolsets=["file"]))

    _assert_recovered(server, result)
    assert not sentinel.exists()
    assert not any(m.get("tool_calls") or m.get("role") == "tool" for m in result["messages"])


def test_an_exact_loop_cut_is_not_counted_as_circling(endpoint, guard_decisions):
    loop = "Checking the queue again.\n" * 3_000  # units under 30 chars: only the exact-loop watch sees it
    server = endpoint(Reply(reasoning=loop), Reply(content=_ANSWER))

    result = _run(_agent(server))

    assert result["completed"] is True and result["final_response"] == _ANSWER
    assert guard_decisions == [("retry", "repetition_recovery")]


@pytest.mark.parametrize(("max_iterations", "remaining", "grace", "calls", "expected"), [
    (10, 5, False, 3, True),
    (10, 0, False, 3, False),   # shared budget spent before the iteration cap
    (3, 5, False, 3, False),    # iteration cap reached with budget left
    (3, 0, True, 3, True),      # the grace call
])
def test_iteration_left_needs_both_the_cap_and_the_budget(max_iterations, remaining, grace, calls, expected):
    agent = SimpleNamespace(max_iterations=max_iterations, iteration_budget=SimpleNamespace(remaining=remaining),
                            _budget_grace_call=grace)

    assert bool(_has_iteration_left(agent, calls)) is expected


# Visible text cannot be taken back: a re-issued answer would follow it, or be stitched onto it.

def test_a_cut_after_a_length_continuation_fragment_is_not_reissued(endpoint):
    server = endpoint(Reply(content="PARTIAL-FRAGMENT of a long answer", finish="length"),
                      Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    result = _run(_agent(server))

    assert len(server.bodies) == 2  # the truncated call and its continuation, which was cut; no third call
    assert (result["completed"], result["failure_reason"]) == (False, "truncated")
    assert "Repetition Detected" in result["final_response"]
    assert _ANSWER not in result["final_response"]  # never "PARTIAL-FRAGMENT ...\n<a different answer>"
    assert result["repetition"]["recoveries"] == 0


def test_text_streamed_ahead_of_the_cut_reasoning_is_not_followed_by_a_second_answer(endpoint):
    server = endpoint(Reply(content="I will now count. ", reasoning=_restated_plan(80), content_first=True),
                      Reply(content=_ANSWER))
    shown: list = []

    result = _run(_agent(server), stream_callback=shown.append)

    assert len(server.bodies) == 1
    assert _ANSWER not in "".join(piece for piece in shown if isinstance(piece, str))
    assert result["repetition"]["recoveries"] == 0


# The instruction is request-local. As a stored user row it was merged into the user's own row (shown
# as their words on resume, re-sent by /retry, one copy per attempt) and replayed in every later request.

def _user_rows(messages: list[dict]) -> list[str]:
    return [json.dumps(m.get("content"), ensure_ascii=False) for m in messages if m.get("role") == "user"]


def test_the_users_row_keeps_only_what_they_typed(endpoint):
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER), Reply(content=_ANSWER))
    agent = _agent(server)

    first = _run(agent)
    _run(agent, "And the next cell?", history=first["messages"])

    assert first["final_response"] == _ANSWER
    assert _FEEDBACK_MARK in server.requests[1]  # the re-issued call carries it
    assert _user_rows(first["messages"]) == ['"Count the molecules."']
    assert _FEEDBACK_MARK not in server.requests[2]  # and the next turn does not replay it


def test_a_second_attempt_sends_one_copy(endpoint):
    _write_config("repetition_guard:\n  recovery:\n    max_attempts: 2\n")
    plan = Reply(reasoning=_restated_plan(80))
    server = endpoint(plan, plan, Reply(content=_ANSWER))

    result = _run(_agent(server))

    assert result["final_response"] == _ANSWER
    assert [request.count(_FEEDBACK_MARK) for request in server.requests] == [0, 1, 1]


def test_an_exhausted_turn_stores_no_instruction(endpoint):
    plan = Reply(reasoning=_restated_plan(80))
    server = endpoint(plan, plan, Reply(content=_ANSWER))
    agent = _agent(server)

    first = _run(agent)
    _run(agent, "Try something else.", history=first["messages"])

    assert "Repetition Detected" in first["final_response"]
    assert not any(_FEEDBACK_MARK in row for row in _user_rows(first["messages"]))
    assert _FEEDBACK_MARK not in server.requests[2]


def test_after_a_tool_round_the_instruction_is_not_stored_as_a_user_row(endpoint, tmp_path):
    """A standalone stored row after a tool result was classified as user-typed by compression."""
    target = tmp_path / "notes.txt"
    target.write_text("seven molecules\n", encoding="utf-8")
    server = endpoint(Reply(tool_call=("read_file", {"path": str(target)})),
                      Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    result = _run(_agent(server, toolsets=["file"]))

    assert result["final_response"] == _ANSWER
    assert _FEEDBACK_MARK in server.requests[2]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert not any(_FEEDBACK_MARK in json.dumps(m, ensure_ascii=False) for m in result["messages"])


# ---- configuration (repetition_guard in config.yaml) ---------------------------------------------

def test_circling_disabled_lets_a_restated_plan_stream_to_the_end(endpoint, guard_decisions):
    _write_config("repetition_guard:\n  circling:\n    enabled: false\n")
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    result = _run(_agent(server))

    assert result["completed"] is True
    assert _FEEDBACK_MARK not in server.requests[1]  # no cut: the thinking-only path answered instead
    assert "repetition" not in result
    assert guard_decisions == []


def test_values_too_large_to_use_fall_back_and_the_turn_still_recovers(endpoint, caplog):
    """A window over 2**63 raised on every request; a ratio past the float range raised in init_agent."""
    _write_config("repetition_guard:\n  circling:\n    window_units: 99999999999999999999\n"
                  f"    stale_ratio: 1{'0' * 400}\n    repeat_count: null\n")
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    with caplog.at_level("WARNING", logger="agent.circling_guard"):
        agent = _agent(server)
    _assert_recovered(server, _run(agent))
    (warning,) = [r.getMessage() for r in caplog.records if r.name == "agent.circling_guard"]
    assert "repetition_guard.circling.window_units -> 60" in warning
    assert "repetition_guard.circling.stale_ratio -> 0.95" in warning
    assert "repetition_guard.circling.repeat_count -> 3" in warning


def test_zero_recovery_attempts_end_the_turn_on_the_first_cut(endpoint, guard_decisions):
    _write_config("repetition_guard:\n  recovery:\n    max_attempts: 0\n")
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER))

    result = _run(_agent(server))

    assert (result["completed"], result["failure_reason"]) == (False, "truncated")
    assert len(server.bodies) == 1
    assert (result["repetition"]["cuts"], result["repetition"]["recoveries"]) == (1, 0)
    assert guard_decisions == [("block", "circling_reasoning_cut")]


def test_two_recovery_attempts_allow_a_second_retry(endpoint):
    _write_config("repetition_guard:\n  recovery:\n    max_attempts: 2\n")
    plan = Reply(reasoning=_restated_plan(80))
    server = endpoint(plan, plan, Reply(content=_ANSWER))

    result = _run(_agent(server))

    _assert_recovered(server, result, requests=3)
    assert result["repetition"]["recoveries"] == 2


def test_a_visible_text_cut_ends_the_turn_without_counting_as_exhaustion(endpoint, guard_decisions):
    _write_config("repetition_guard:\n  recovery:\n    max_attempts: 2\n")
    loop = "The deploy is still pending; checking the status again now.\n" * 2000
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=loop))

    result = _run(_agent(server))

    assert (result["completed"], result["failure_reason"]) == (False, "truncated")
    assert len(server.bodies) == 2  # the reasoning cut recovered once; the visible-text cut ended the turn
    assert ("halt", "repetition_recovery_exhausted") not in guard_decisions


def test_a_visible_text_cut_after_the_only_recovery_is_not_exhaustion(endpoint, guard_decisions):
    """With the default single attempt already used, a visible-text cut still ends the turn on its own
    account: it is never recovered, so the recovery budget did not stop it."""
    loop = "The deploy is still pending; checking the status again now.\n" * 2000
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=loop))

    result = _run(_agent(server))

    assert (result["completed"], result["failure_reason"]) == (False, "truncated")
    assert len(server.bodies) == 2
    assert guard_decisions == [("block", "circling_reasoning_cut"), ("retry", "repetition_recovery")]


def test_recovery_with_reasoning_off_disables_reasoning_on_the_retry_only(endpoint):
    _write_config("agent:\n  reasoning_effort: high\nrepetition_guard:\n  recovery:\n    reasoning: off\n")
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(content=_ANSWER), Reply(content=_ANSWER))
    agent = _agent(server)

    first = _run(agent)
    _run(agent, "Thanks.", history=first["messages"])

    assert first["completed"] is True and _FEEDBACK_MARK in server.requests[1]
    assert len(server.bodies) == 3
    cut, retry, next_turn = (_reasoning_fields(body) for body in server.bodies)
    assert retry != cut
    assert next_turn == cut  # one-shot: the next request is back to the configured reasoning


def _reasoning_fields(body: dict) -> dict:
    return {key: value for key, value in body.items() if "reason" in key or key == "thinking"} | {
        key: value for key, value in (body.get("extra_body") or {}).items() if "reason" in key}


def test_rate_limited_recovery_keeps_reasoning_off_until_its_tool_reply(endpoint, tmp_path):
    _write_config("repetition_guard:\n  recovery:\n    reasoning: off\n")
    target = tmp_path / "sample.txt"
    target.write_text("seven molecules\n", encoding="utf-8")
    server = endpoint(Reply(reasoning=_restated_plan(80)), Reply(rate_limited=True),
                      Reply(tool_call=("read_file", {"path": str(target)})), Reply(content=_ANSWER))

    result = _run(_agent(server, toolsets=["file"]))

    assert result["final_response"] == _ANSWER
    cut, limited, retried, after_tool = (_reasoning_fields(body) for body in server.bodies)
    assert limited["reasoning_effort"] == retried["reasoning_effort"] == "none"
    assert after_tool == cut and cut["reasoning_effort"] != "none"


def test_a_streamed_refusal_surfaces_only_public_text(endpoint, caplog):
    # The refusal frame also carries circling reasoning: the frame is terminal, so it is not cut,
    # and the refusal copy, warning and returned error must not quote that private reasoning.
    server = endpoint(Reply(reasoning=_restated_plan(80), finish="content_filter", single_frame=True))

    with caplog.at_level("WARNING"):
        result = _run(_agent(server))

    assert len(server.bodies) == 1 and result["completed"] is not True
    surfaced = json.dumps({k: v for k, v in result.items() if k != "messages"}, ensure_ascii=False, default=str)
    assert "the model returned no explanation" in result["final_response"]
    for text in (surfaced, caplog.text):
        assert not any(statement.lower() in text.lower() for statement in _PLAN)


def test_a_localized_text_with_an_inline_tag_still_dispatches_its_tool(endpoint, tmp_path):
    # "İ".lower() is two code points: tag offsets must stay in the original string's coordinates.
    index = tmp_path / "cities.txt"
    index.write_text("City index ready.", encoding="utf-8")
    cities = "İstanbul, İzmir, İzmit, İnegöl, İskenderun, İznik, İpsala, İnebolu, İdil, İbradı. <think></think>"
    server = endpoint(Reply(content=cities, tool_call=("read_file", {"path": str(index)})),
                      Reply(content="City index ready."))

    result = _run(_agent(server, toolsets=["file"]))

    assert (result["completed"], result["final_response"]) == (True, "City index ready.")
    assert len(server.bodies) == 2
    assert any(m["role"] == "tool" for m in result["messages"])
