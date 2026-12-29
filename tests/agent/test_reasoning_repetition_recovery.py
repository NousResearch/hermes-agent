"""Exercise the guard, original tool checkpoint, and recovery through real chat SSE/HTTP."""
from __future__ import annotations

import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


MODEL = "Inkling-2-Mini"
ANSWER = "The requested inspection is complete; the recorded results agree."
SHOWN = "This was visible before the cut."
LOOP = "I should check the same record again; I should check the same record again.\n"


def text(value=ANSWER, finish="stop", *, usage=None):
    frames = [{"delta": {"content": value}}, {"delta": {}, "reason": finish}]
    if usage is not None:
        frames.append({"usage_only": usage})
    return frames


def loop(channel="reasoning_content", *, shown=False, usage=None):
    first = True
    if shown:
        yield {"delta": {"content": SHOWN}}
        first = False
    # This is ordinary SSE without a length finish. Only the stream watch can close it.
    for _ in range(1600):
        frame = {"delta": {channel: LOOP}}
        if usage is not None and first:
            frame["usage"] = usage
            first = False
        yield frame
    yield {"delta": {}, "reason": "stop"}


def tools(name, args_list, *, usage=None):
    calls = [{"index": i, "id": f"call_{i}", "type": "function",
              "function": {"name": name, "arguments": json.dumps(args)}}
             for i, args in enumerate(args_list)]
    frames = [{"delta": {"tool_calls": calls}}, {"delta": {}, "reason": "tool_calls"}]
    if usage is not None:
        frames.append({"usage_only": usage})
    return frames


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)
    monkeypatch.setattr("agent.title_generator.start_title_upgrade", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    db = open_persistence(profile_scope(home=tmp_path))
    wire = SimpleNamespace(chats=[], renders=[], render_mode="working", after_render=None, script=deque(),
                           traceparents=[])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply_json(self, value, status=200):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply_json({"object": "list", "data": [{"id": MODEL, "object": "model",
                                                       "context_length": 1048576}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/apply-template":
                wire.renders.append(body)
                if wire.after_render:
                    wire.after_render(body)
                values = {"high": ".9", "medium": ".7", "low": ".2", "minimal": ".1"}
                effort = values.get(body.get("reasoning_effort"), ".9") if wire.render_mode == "working" else ".9"
                self.reply_json({"prompt": f"<|message_system|><|content_text|>Thinking effort level: 0{effort}<|end_message|>"})
                return
            if self.path != "/v1/chat/completions":
                self.reply_json({}, 404)
                return
            wire.chats.append(body)
            wire.traceparents.append(self.headers.get("traceparent"))
            if not wire.script:
                self.reply_json({"error": {"message": "Unexpected extra generation"}}, 400)
                return
            frames = wire.script.popleft()
            if isinstance(frames, int):
                self.reply_json({"error": {"message": "Fixture provider error"}}, frames)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for frame in frames:
                    chunk = {"id": "chat-fixture", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
                    if isinstance(frame, dict):
                        if "usage_only" in frame:
                            chunk["choices"] = []
                            chunk["usage"] = frame["usage_only"]
                        else:
                            chunk["choices"] = [{"index": 0, "delta": frame.get("delta", {}),
                                                 "finish_reason": frame.get("reason")}]
                            if frame.get("usage") is not None:
                                chunk["usage"] = frame["usage"]
                    else:  # legacy (delta, finish_reason) tuple
                        delta, reason = frame
                        chunk["choices"] = [{"index": 0, "delta": delta, "finish_reason": reason}]
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # the real guard closed a deliberately unfinished stream

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    agent = AIAgent(model=MODEL, provider="custom", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    api_key="fixture", api_mode="chat_completions", quiet_mode=True, skip_memory=True,
                    skip_context_files=True, enabled_toolsets=["file"], max_iterations=6,
                    persistence=db, session_id="repetition-recovery", save_trajectories=False,
                    request_overrides={"extra_body": {"reasoning_effort": "high"}})
    dispatched = []

    def progress(event, name, *_args, **_kwargs):
        if event == "tool.completed":
            dispatched.append(name)

    agent.tool_progress_callback = progress
    deltas = []
    agent.stream_delta_callback = deltas.append

    def run(*script, prompt="Write an inspection summary.", history=None):
        wire.script = deque(script)
        return agent.run_conversation(prompt, conversation_history=history)

    try:
        yield SimpleNamespace(agent=agent, db=db, wire=wire, dispatched=dispatched,
                              deltas=deltas, run=run, tmp_path=tmp_path,
                              traceparents=wire.traceparents)
    finally:
        agent.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        db.close()


def test_recovery_reuses_five_committed_reads_and_restores_the_normal_next_request(runtime):
    from tests.fixtures.storage_read import conversation

    runtime.agent.stream_delta_callback = None  # unattended turns may have no display consumer
    args = []
    for i in range(5):
        path = runtime.tmp_path / f"record-{i}.txt"
        path.write_text(f"Recorded outcome {i}")
        args.append({"path": str(path)})
    prompt = "Summarize the five recorded inspections.\n" + " context" * 77000
    result = runtime.run(tools("read_file", args), loop(), text(), prompt=prompt)
    assert result["completed"] is True, result["final_response"]
    assert result["final_response"] == ANSWER
    assert result["api_calls"] == 3
    assert runtime.dispatched == ["read_file"] * 5
    initial, cut, retry = runtime.wire.chats
    assert [request["reasoning_effort"] for request in (initial, cut, retry)] == ["high", "high", "low"]
    assert retry == {**cut, "reasoning_effort": "low", "tool_choice": "none"}
    recorded = [row for row in retry["messages"] if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in recorded] == [f"call_{i}" for i in range(5)]
    assert all(f"Recorded outcome {i}" in row["content"] for i, row in enumerate(recorded))
    durable = conversation(runtime.db, runtime.agent.session_id)
    durable_tools = sorted((row for row in durable if row["role"] == "tool"), key=lambda row: row["tool_call_id"])
    # Concurrent tool batches commit rows as each result lands, so durability order is completion
    # order; the retry wire keeps the call order the model asked for.
    assert [row["tool_call_id"] for row in durable_tools] == [f"call_{i}" for i in range(5)]
    assert all(f"Recorded outcome {i}" in row["content"] for i, row in enumerate(durable_tools))
    assert durable[-1]["content"] == ANSWER
    assert all(p["messages"] == [{"role": "user", "content": "Template capability check."}]
               for p in runtime.wire.renders)
    assert LOOP.strip() not in json.dumps(result["messages"])
    next_result = runtime.run(text("Subsequent turn answered normally."), prompt="Confirm the next turn.", history=result["messages"])
    assert next_result["completed"] is True
    assert runtime.wire.chats[-1]["reasoning_effort"] == "high"
    assert runtime.wire.chats[-1].get("tool_choice") != "none"


@pytest.mark.parametrize(("retry_reply", "error"), [
    ("loop", "also entered a repetition loop"),
    ("tool", "No tools were run by the retry"),
    ("http", "HTTP 503"),
    ("length", "did not produce a complete answer"),
])
def test_recovery_never_retries_again_or_dispatches_tools(runtime, monkeypatch, retry_reply, error):
    fallback_attempts = []
    monkeypatch.setattr(runtime.agent, "_try_activate_fallback", lambda *a, **k: fallback_attempts.append(True))
    reply = {"loop": loop(), "tool": tools("read_file", [{"path": "never-read"}]),
             "http": 503, "length": text("Another partial.", "length")}[retry_reply]
    result = runtime.run(loop(), reply)
    assert not result["completed"]
    assert error in result["error"]
    assert result["failure_retryable"] is False
    assert result["api_calls"] == len(runtime.wire.chats) == 2
    assert runtime.wire.chats[-1]["reasoning_effort"] == "low"
    assert runtime.dispatched == []
    assert fallback_attempts == []
    assert not any(delta and "Another partial" in delta for delta in runtime.deltas)


def test_no_recovery_after_a_tool_with_potential_side_effects(runtime):
    path = runtime.tmp_path / "bounded-write.txt"
    result = runtime.run(tools("write_file", [{"path": str(path), "content": "one write"}]), loop())
    assert not result["completed"]
    assert "reconcile" in result["error"]
    assert path.read_text() == "one write"
    assert runtime.dispatched == ["write_file"]
    assert any(row.get("tool_call_id") == "call_0" for row in result["messages"])
    assert len(runtime.wire.chats) == 2
    assert runtime.wire.renders == []


def test_shown_partial_answer_is_never_replaced_or_reported_as_complete(runtime):
    result = runtime.run(loop(shown=True))
    assert SHOWN in "".join(delta for delta in runtime.deltas if delta)
    assert not result["completed"]
    assert "incomplete and was not restarted" in result["error"]
    assert len(runtime.wire.chats) == 1
    assert runtime.wire.renders == []
    assert all(SHOWN not in row.get("content", "") for row in result["messages"])


@pytest.mark.parametrize("mode", ["content-loop", "plain-length", "unproven-effort", "http-error"])
def test_only_typed_reasoning_cut_with_proven_lower_effort_can_recover(runtime, mode):
    if mode == "content-loop":
        result = runtime.run(loop("content"))
        assert not result["completed"]
        assert len(runtime.wire.chats) == 1 and not runtime.wire.renders
    elif mode == "plain-length":
        result = runtime.run(text("A useful start.", "length"), text("The ordinary continuation."))
        assert result["completed"] is True
        assert [p["reasoning_effort"] for p in runtime.wire.chats] == ["high", "high"]
        assert not runtime.wire.renders
    elif mode == "http-error":
        result = runtime.run(400)
        assert not result["completed"]
        assert "Repetition Detected" not in result["final_response"]
        assert all(request["reasoning_effort"] == "high" for request in runtime.wire.chats)
        assert not runtime.wire.renders
    else:
        runtime.wire.render_mode = "ignored"
        result = runtime.run(loop())
        assert not result["completed"]
        assert "did not verify" in result["error"]
        assert result["api_calls"] == len(runtime.wire.chats) == 1
        assert len(runtime.wire.renders) == 2


@pytest.mark.parametrize("stop", ["user", "drain", "lease", "route"])
def test_stop_or_loss_of_turn_authority_before_send_prevents_recovery(runtime, monkeypatch, stop):
    drained = threading.Event()
    monkeypatch.setattr("gateway.drain_control.drain_requested", drained.is_set)

    def after_render(body):
        if body.get("reasoning_effort") != "low":
            return
        if stop == "user":
            runtime.agent.interrupt("User pressed Stop")
        elif stop == "drain":
            drained.set()
        elif stop == "lease":
            runtime.db.coordination.release_turn_lease(session_id=runtime.agent.session_id,
                    holder=runtime.agent._active_session_turn_lease_holder)
        else:
            runtime.agent.model = "newly-selected-model"

    runtime.wire.after_render = after_render
    result = runtime.run(loop())
    assert not result["completed"]
    assert result["api_calls"] == len(runtime.wire.chats) == 1
    assert len(runtime.wire.renders) == 2
    if stop == "user":
        assert result["interrupted"] is True
    else:
        assert {"drain": "draining", "lease": "verified session lease", "route": "route changed"}[stop] in result["error"]


def test_recovery_lowers_the_actual_wire_default_without_storing_an_override(runtime):
    runtime.agent.request_overrides.clear()
    result = runtime.run(loop(), text())
    assert result["completed"] is True
    original, recovered = runtime.wire.chats
    assert original["reasoning_effort"] == "medium"
    assert recovered["reasoning_effort"] == "low"
    assert not runtime.agent.request_overrides


def test_checkpoint_rejects_missing_durability_and_explicitly_unknown_read_results():
    from agent.turn_repetition_recovery import checkpoint_problem
    from persistence.conversation.messages import DB_PERSISTED_MARKER_KEY

    user = {"role": "user", "content": "Summarize the recorded result."}
    assistant = {"role": "assistant", "tool_calls": [{"id": "call_0", "function": {"name": "read_file", "arguments": "{}"}}]}
    result = {"role": "tool", "tool_call_id": "call_0", "content": "Recorded result"}
    request = {"messages": [user, assistant, result]}
    assert checkpoint_problem(request["messages"], 0, request, durable=True) == "The completed tool rows were not verified as committed."
    committed_tool = {**result, DB_PERSISTED_MARKER_KEY: True}
    committed = [user, {**assistant, DB_PERSISTED_MARKER_KEY: True}, committed_tool]
    assert checkpoint_problem(committed, 0, request, durable=True) is None
    assert "uncertain" in checkpoint_problem([*committed[:-1], {**committed_tool, "effect_disposition": "unknown"}],
                                             0, request, durable=True)
    assert "checkpoint" in checkpoint_problem(committed, 0, {"messages": [user, assistant]}, durable=True)


CUT_USAGE = {"prompt_tokens": 31, "completion_tokens": 4, "total_tokens": 35,
             "completion_tokens_details": {"reasoning_tokens": 2}}
RETRY_USAGE = {"prompt_tokens": 101, "completion_tokens": 17, "total_tokens": 118,
               "completion_tokens_details": {"reasoning_tokens": 3}}


def _ledger(runtime):
    """(api_calls, input, output, reasoning) from memory, asserted equal to the flushed state.db row."""
    assert runtime.db.usage.flush_usage()
    record = runtime.db.sessions.get(runtime.agent.session_id)
    memory = (runtime.agent.session_api_calls, runtime.agent.session_input_tokens,
              runtime.agent.session_output_tokens, runtime.agent.session_reasoning_tokens)
    persisted = (record.api_call_count, record.input_tokens, record.output_tokens, record.reasoning_tokens)
    assert persisted == memory
    return memory


def test_recovery_books_cut_and_retry_usage_in_the_session_ledger(runtime):
    result = runtime.run(loop(usage=CUT_USAGE), text(usage=RETRY_USAGE))
    assert result["completed"] is True
    assert result["api_calls"] == 2
    assert _ledger(runtime) == (2, 132, 21, 5)


def test_cut_usage_is_booked_when_recovery_is_refused(runtime):
    runtime.wire.render_mode = "ignored"  # lower effort cannot be verified: recovery is refused
    result = runtime.run(loop(usage=CUT_USAGE))
    assert not result["completed"]
    assert len(runtime.wire.chats) == 1
    assert _ledger(runtime) == (1, 31, 4, 2)


def test_cut_without_usage_still_counts_its_call(runtime):
    runtime.wire.render_mode = "ignored"
    result = runtime.run(loop())
    assert not result["completed"]
    assert _ledger(runtime) == (1, 0, 0, 0)


def test_ordinary_reply_usage_ledger_control(runtime):
    result = runtime.run(text(usage=RETRY_USAGE))
    assert result["completed"] is True
    assert _ledger(runtime) == (1, 101, 17, 3)


@pytest.mark.parametrize("retry_reply,expected_error", [
    (text("Another partial.", "length", usage=RETRY_USAGE), "did not produce a complete answer"),
    (tools("read_file", [{"path": "never-read"}], usage=RETRY_USAGE), "requested tool work"),
])
def test_rejected_recovery_response_is_booked_once(runtime, retry_reply, expected_error):
    result = runtime.run(loop(usage=CUT_USAGE), retry_reply)
    assert not result["completed"]
    assert expected_error in result["error"]
    assert _ledger(runtime) == (2, 132, 21, 5)


def test_request_identity_masks_only_the_valid_trace_span():
    from agent.turn_repetition_recovery import _request_identity

    trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    first = {"model": MODEL, "extra_headers": {"Traceparent": f"00-{trace}-{'1' * 16}-01", "x-app": "v1"}}
    same_trace_new_span = {"model": MODEL,
                           "extra_headers": {"Traceparent": f"00-{trace}-{'2' * 16}-01", "x-app": "v1"}}
    other_trace = {"model": MODEL,
                   "extra_headers": {"Traceparent": f"00-{'f' * 32}-{'2' * 16}-01", "x-app": "v1"}}
    other_app_header = {"model": MODEL,
                        "extra_headers": {"Traceparent": f"00-{trace}-{'2' * 16}-01", "x-app": "v2"}}
    assert _request_identity(first) == _request_identity(same_trace_new_span)
    assert _request_identity(first) != _request_identity(other_trace)
    assert _request_identity(first) != _request_identity(other_app_header)


def test_managed_trace_span_change_does_not_refuse_recovery(runtime, monkeypatch):
    from agent import relay_llm

    real_stream = relay_llm.stream
    spans = iter(range(1, 64))
    trace = "4bf92f3577b34da6a3ce929d0e0e4736"

    def stream(request, stream_factory, **kwargs):
        body = dict(request)
        headers = dict(body.get("extra_headers") or {})
        headers["traceparent"] = f"00-{trace}-{next(spans):016x}-01"  # Relay: same trace, fresh span per attempt
        body["extra_headers"] = headers
        return real_stream(body, stream_factory, **kwargs)

    monkeypatch.setattr(relay_llm, "stream", stream)
    result = runtime.run(loop(), text())
    assert result["completed"] is True
    assert result["final_response"] == ANSWER
    first, retry = runtime.traceparents
    assert first.split("-")[1] == retry.split("-")[1] == trace
    assert first.split("-")[2] != retry.split("-")[2]  # the new span stayed on the wire


def test_changed_application_header_still_blocks_recovery(runtime, monkeypatch):
    from agent import relay_llm

    real_stream = relay_llm.stream
    attempt = iter(range(4))

    def stream(request, stream_factory, **kwargs):
        body = dict(request)
        headers = dict(body.get("extra_headers") or {})
        headers["x-application-header"] = f"attempt-{next(attempt)}"
        body["extra_headers"] = headers
        return real_stream(body, stream_factory, **kwargs)

    monkeypatch.setattr(relay_llm, "stream", stream)
    result = runtime.run(loop(), text())
    assert not result["completed"]
    assert "original request or route changed" in result["error"]
    assert len(runtime.wire.chats) == 1  # the changed request never reached a provider
    assert runtime.wire.renders == []


def _stream_end_observer(monkeypatch):
    from agent.plugin_stream_hooks import shutdown_plugin_stream_hook_dispatcher

    shutdown_plugin_stream_hook_dispatcher()
    events = []
    callbacks = {"on_stream_end": [lambda **kwargs: events.append(kwargs)]}
    monkeypatch.setattr("hermes_cli.plugins.iter_hook_callbacks", lambda name: tuple(callbacks.get(name, ())))
    return events, shutdown_plugin_stream_hook_dispatcher


def test_recovery_stream_end_carries_the_validated_answer(runtime, monkeypatch):
    events, shutdown = _stream_end_observer(monkeypatch)
    try:
        result = runtime.run(loop(), text())
    finally:
        shutdown(5.0)  # drains every queued observer event before the assertions
    assert result["completed"] is True
    cut, recovered = events
    assert cut["finished"] is False and cut["final_text"] == "" and "Repetition guard cut" in cut["error"]
    assert recovered["finished"] is True and recovered["error"] is None
    assert recovered["final_text"] == ANSWER


def test_rejected_recovery_stream_end_is_a_failure_without_discarded_text(runtime, monkeypatch):
    events, shutdown = _stream_end_observer(monkeypatch)
    try:
        result = runtime.run(loop(), text("Another partial.", "length"))
    finally:
        shutdown(5.0)
    assert not result["completed"]
    cut, recovered = events
    assert cut["error"] == "Repetition guard cut the stream"
    assert recovered["finished"] is False and recovered["final_text"] == ""
    assert "did not produce a complete answer" in recovered["error"]
    assert "Another partial." not in recovered["final_text"]


def test_tool_request_recovery_stream_end_is_a_failure(runtime, monkeypatch):
    events, shutdown = _stream_end_observer(monkeypatch)
    try:
        result = runtime.run(loop(), tools("read_file", [{"path": "never-read"}]))
    finally:
        shutdown(5.0)
    assert not result["completed"]
    assert events[1]["finished"] is False and events[1]["final_text"] == ""
    assert "requested tool work" in events[1]["error"]


def test_failed_recovery_publishes_one_terminal_stream_end(runtime, monkeypatch):
    events, shutdown = _stream_end_observer(monkeypatch)
    try:
        result = runtime.run(loop(), 503)
    finally:
        shutdown(5.0)
    assert not result["completed"]
    assert len(events) == 2  # no additional terminal event may follow the failure
    assert events[1]["finished"] is False and events[1]["final_text"] == ""
    assert "HTTP 503" in events[1]["error"]


def test_recovery_stream_end_reflects_the_output_transform(runtime, monkeypatch):
    from agent import turn_finalizer

    real_transform = turn_finalizer.apply_llm_output_transform

    def rewrite(agent, final_response, **kwargs):
        if final_response == ANSWER:
            return final_response + " [transformed]", True, final_response
        return real_transform(agent, final_response, **kwargs)

    monkeypatch.setattr(turn_finalizer, "apply_llm_output_transform", rewrite)
    events, shutdown = _stream_end_observer(monkeypatch)
    try:
        result = runtime.run(loop(), text())
    finally:
        shutdown(5.0)
    assert result["completed"] is True
    assert result["final_response"].endswith("[transformed]")
    assert events[1]["final_text"] == result["final_response"]
