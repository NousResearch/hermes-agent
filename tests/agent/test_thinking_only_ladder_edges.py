"""Thinking-only ladder edges: a blank reply to a reminder, tool-error feedback, wire settings.

* A blank reply to the first completion reminder used to drop to a plain empty retry, which
  re-sent the turn's original request.
* A reasoning-only streak that ended in invalid tool-call feedback kept its spent ladder, so the
  next reasoning-only reply ended the turn ("No reply") where main recovered.
* Recovery must never change the request's reasoning settings: some OpenAI-compatible servers
  (vLLM releases whose ``reasoning_effort`` schema has no ``"none"``) reject an override with 400.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

_EMPTY = {"role": "assistant", "content": None}
_REASONING = {"role": "assistant", "content": None, "reasoning_content": "Let me think about the answer again."}
_ANSWER = {"role": "assistant", "content": "VISIBLE-ANSWER"}
_REPLY = {"E": (_EMPTY, "stop"), "R": (_REASONING, "tool_calls"), "A": (_ANSWER, "stop")}


def _run(tmp_path, monkeypatch, script: str, *, toolsets=(), provider="openai-compat", fallback=None,
         fallback_requests=None, **agent_options):
    """One turn against a provider that answers request i with ``script[i]`` (last letter repeats).
    ``X`` answers with an empty ``choices`` list; ``fallback_requests`` collects the fallback's requests."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model:\n  supports_vision: true\n  context_length: 128000\n"
        "auxiliary:\n  title_generation:\n    enabled: false\n"
    )
    from run_agent import AIAgent
    import agent.turn_empty_response as recovery

    monkeypatch.setattr(recovery, "interruptible_backoff_sleep", lambda *a, **kw: None)
    sent, fb_sent = [], (fallback_requests if fallback_requests is not None else [])

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            target, seq = (fb_sent, fallback) if request.get("model") == "fb-model" else (sent, script)
            target.append(request)
            step = seq[min(len(target), len(seq)) - 1]
            message, finish = _REPLY.get(step, (_EMPTY, "stop"))
            if request.get("stream"):
                delta = {k: v for k, v in message.items() if v is not None}
                if "tool_calls" in delta:
                    delta["tool_calls"] = [{**tc, "index": i} for i, tc in enumerate(delta["tool_calls"])]
                chunks = [{"id": "x", "object": "chat.completion.chunk", "model": request.get("model"), "created": 0,
                           "choices": [{"index": 0, "delta": d, "finish_reason": f}]}
                          for d, f in ((delta, None), ({}, finish))]
                body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({
                "id": "x", "model": "test-model", "created": 0,
                "choices": [] if step == "X" else [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        agent = None
        if fallback:
            agent_options["fallback_model"] = {"provider": "custom", "model": "fb-model", "api_key": "fb-key",
                                               "base_url": f"http://127.0.0.1:{server.server_port}/v1"}
        try:
            agent = AIAgent(
                model="test-model", provider=provider, api_key="test-key",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                enabled_toolsets=list(toolsets), quiet_mode=True, skip_context_files=True,
                skip_memory=True, save_trajectories=False, **agent_options,
            )
            agent._disable_streaming = True
            agent._use_prompt_caching = False
            agent.compression_enabled = False
            agent.tool_delay = 0
            statuses = []
            buffered = agent._buffer_diagnostic_status
            agent._buffer_diagnostic_status = lambda text, *a, **kw: (statuses.append(str(text)), buffered(text, *a, **kw))[1]
            result = agent.run_conversation("Answer briefly.")
        finally:
            if agent is not None:
                agent.client.close()
            server.shutdown()
            thread.join(timeout=5)
    return result, sent, statuses


def test_blank_reply_to_first_reminder_continues_the_ladder(tmp_path, monkeypatch):
    result, sent, _ = _run(tmp_path, monkeypatch, "REA")
    prompts = [json.dumps(request["messages"], sort_keys=True) for request in sent]
    assert result["final_response"] == "VISIBLE-ANSWER"
    assert len(prompts) == 3 and len(set(prompts)) == 3


@pytest.mark.parametrize(("name", "args", "calls"), [("no_such_tool", "{}", 1), ("terminal", "{!}", 3)])
def test_tool_error_feedback_starts_a_fresh_ladder(tmp_path, monkeypatch, name, args, calls):
    call = {"id": "bad-call", "type": "function", "function": {"name": name, "arguments": args}}
    monkeypatch.setitem(_REPLY, "T", ({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"))
    result, sent, _ = _run(tmp_path, monkeypatch, "RRR" + "T" * calls + "RRA", toolsets=["terminal"])
    feedback = sent[3 + calls]["messages"][-1]
    assert feedback["role"] == "tool" and feedback["tool_call_id"] == "bad-call"
    assert result["final_response"] == "VISIBLE-ANSWER"


@pytest.mark.parametrize("reasoning", [None, {"enabled": True, "effort": "high"}], ids=["unset", "high"])
def test_recovery_never_changes_reasoning_settings_on_the_wire(tmp_path, monkeypatch, reasoning):
    options = {"reasoning_config": reasoning} if reasoning else {}
    result, sent, _ = _run(tmp_path, monkeypatch, "RRRA", provider="custom", max_tokens=2048, **options)
    assert result["final_response"] == "VISIBLE-ANSWER" and len(sent) == 4
    settings = [{k: v for k, v in request.items() if k != "messages"} for request in sent]
    assert all(s == settings[0] for s in settings), settings
    assert all(r["messages"][:-1] == sent[0]["messages"][:-1] for r in sent)  # hints are request-local
    assert len({json.dumps(r["messages"], sort_keys=True) for r in sent}) == 4


@pytest.mark.parametrize("script", ["REEA", "RREA", "RRREA", "RREEEE"])
def test_blank_replies_inside_the_ladder_never_resend_an_earlier_request(tmp_path, monkeypatch, script):
    _, sent, _ = _run(tmp_path, monkeypatch, script)
    prompts = [json.dumps(request["messages"], sort_keys=True) for request in sent]
    assert len(set(prompts)) == len(prompts), "a retry re-sent an earlier request of the same turn"
    assert len(sent) <= 4  # original, two reminders, the one hinted retry


def test_reasoning_and_broken_tool_calls_in_a_cycle_still_end_the_turn(tmp_path, monkeypatch):
    call = {"id": "bad-call", "type": "function", "function": {"name": "terminal", "arguments": "{!}"}}
    monkeypatch.setitem(_REPLY, "T", ({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"))
    result, sent, _ = _run(tmp_path, monkeypatch, "RRRTTT" * 40 + "A", toolsets=["terminal"])
    assert len(sent) < 30, f"the turn kept going for {len(sent)} requests"
    assert result["final_response"] != "VISIBLE-ANSWER"


def test_fallback_model_gets_the_full_ladder(tmp_path, monkeypatch):
    result, _, _ = _run(tmp_path, monkeypatch, "R", fallback="RRA")
    assert result["final_response"] == "VISIBLE-ANSWER"


@pytest.mark.parametrize("script", ["RRLEEA", "RRLEEEA"])
def test_visible_text_cut_by_length_ends_the_ladder(tmp_path, monkeypatch, script):
    fragment = "Here is the first part of the"
    monkeypatch.setitem(_REPLY, "L", ({"role": "assistant", "content": fragment}, "length"))
    result, sent, _ = _run(tmp_path, monkeypatch, script)
    assert fragment in result["final_response"] and "VISIBLE-ANSWER" in result["final_response"]
    assert len(sent) == len(script)


def test_a_landed_tool_call_rearms_the_tool_error_ladder_refresh(tmp_path, monkeypatch):
    bad = {"id": "bad-call", "type": "function", "function": {"name": "terminal", "arguments": "{!}"}}
    good = {"id": "good-call", "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": "echo ok"})}}
    monkeypatch.setitem(_REPLY, "T", ({"role": "assistant", "content": None, "tool_calls": [bad]}, "tool_calls"))
    monkeypatch.setitem(_REPLY, "V", ({"role": "assistant", "content": None, "tool_calls": [good]}, "tool_calls"))
    # stall, feedback (refresh), stall, a real tool call, stall, feedback (refresh again), answer
    result, sent, _ = _run(tmp_path, monkeypatch, "RRRTTTRRRVRRRTTTRRA", toolsets=["terminal"])
    assert any(m.get("tool_call_id") == "good-call" for r in sent for m in r["messages"])
    assert result["final_response"] == "VISIBLE-ANSWER"


_FIRST_HINT, _SECOND_HINT = "Do not keep thinking", "second reply in a row"
_FINAL_HINT = "Earlier attempts produced internal reasoning"


def _hints(requests):
    """Which completion reminder each request's last message carries ("-" for none)."""
    return [next((h for h in (_FIRST_HINT, _SECOND_HINT, _FINAL_HINT) if h in json.dumps(r["messages"][-1])), "-")
            for r in requests]


@pytest.fixture
def reasoning_stops(monkeypatch):
    """Reasoning-only replies that end with an ordinary ``stop``."""
    monkeypatch.setitem(_REPLY, "R", (_REASONING, "stop"))


@pytest.mark.parametrize("through_tool", [False, True], ids=["answer", "tool-then-answer"])
def test_visible_length_progress_drops_the_queued_final_hint(tmp_path, monkeypatch, reasoning_stops, through_tool):
    # A spent ladder, then visible text cut by length: the continuation must not carry the old
    # final hint, and a later stall after a landed tool call gets a full ladder again.
    notes = tmp_path / "notes.txt"
    notes.write_text("review sample")
    call = {"id": "read", "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": str(notes)})}}
    monkeypatch.setitem(_REPLY, "T", ({"role": "assistant", "tool_calls": [call], "content": None}, "tool_calls"))
    monkeypatch.setitem(_REPLY, "L", ({"role": "assistant", "content": "Visible first sentence."}, "length"))
    script = "RRRLTRRRRA" if through_tool else "RRRLA"
    result, sent, _ = _run(tmp_path, monkeypatch, script, toolsets=["file"])
    if through_tool:
        assert any("review sample" in str(m["content"])
                   for r in sent for m in r["messages"] if m.get("tool_call_id") == "read")
    assert _hints(sent)[4] == "-"
    assert "Visible first sentence." in result["final_response"]
    assert "VISIBLE-ANSWER" in result["final_response"]


def test_whitespace_cut_by_length_does_not_rearm_the_reminders(tmp_path, monkeypatch, reasoning_stops):
    from agent import empty_response_guard

    monkeypatch.setattr(empty_response_guard, "empty_retry_budget", lambda *args: 1)
    monkeypatch.setitem(_REPLY, "W", ({"role": "assistant", "content": "  \n "}, "length"))
    _, _, statuses = _run(tmp_path, monkeypatch, "RRWRRRRR", max_iterations=10)
    assert len([s for s in statuses if "completion (" in s]) == 2


@pytest.mark.parametrize("error", ["empty-choices", 402, 404])
def test_fallback_after_a_primary_error_mid_ladder_gets_a_fresh_ladder(tmp_path, monkeypatch, reasoning_stops, error):
    # The primary fails on its second reminder; the fallback must start without the primary's
    # spent ladder and still reach its answer on its third request.
    import httpx

    send = httpx.Client.send
    primary_requests = []

    def reply(client, request, **kwargs):
        if request.url.path.endswith("/chat/completions") and json.loads(request.content).get("model") == "test-model":
            primary_requests.append(request)
            if error != "empty-choices" and len(primary_requests) >= 3:
                message = "Insufficient credits" if error == 402 else "model not found"
                return httpx.Response(error, request=request, json={"error": {"message": message}})
        return send(client, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", reply)
    fallback_requests = []
    result, _, _ = _run(tmp_path, monkeypatch, "RRX", fallback="RRA", fallback_requests=fallback_requests)
    assert result["final_response"] == "VISIBLE-ANSWER"
    assert _hints(fallback_requests) == ["-", _FIRST_HINT, _SECOND_HINT]


@pytest.mark.parametrize("high_cost", [False, True], ids=["ordinary", "high-cost"])
def test_a_blank_before_the_ladder_keeps_the_hinted_retry(tmp_path, monkeypatch, reasoning_stops, high_cost):
    # A blank before the first reminder must not use up the retry after the final hint; the
    # total cost ceiling still applies to an expensive request.
    from agent import empty_response_guard

    if high_cost:
        monkeypatch.setattr(empty_response_guard, "empty_retry_budget", lambda *args: 1)
    result, sent, _ = _run(tmp_path, monkeypatch, "ERRRA")
    assert len(sent) == (4 if high_cost else 5)
    assert ("VISIBLE-ANSWER" in (result["final_response"] or "")) == (not high_cost)
