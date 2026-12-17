"""A model that echoes the post-tool empty-response nudge never has that echo published (#168361)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from agent.turn_final_response import _NUDGE_ECHO_HINT_HEAD, _NUDGE_ECHO_RETRY_HINT, _empty_nudge_echo_action
from session_rules.turns import _EMPTY_TOOL_RESPONSE_NUDGE

NARRATED_ECHO = f"Plan: {_EMPTY_TOOL_RESPONSE_NUDGE} I will summarise the notes next."
ANSWER = "The release is on Friday."


def _agent(nudged: bool = True) -> SimpleNamespace:
    statuses: list = []
    return SimpleNamespace(
        _post_tool_empty_retried=nudged, _nudge_echo_retried=False, _empty_response_retry_hint=None,
        _current_streamed_assistant_text="streamed echo", _strip_think_blocks=lambda text: text,
        _buffer_diagnostic_status=statuses.append, statuses=statuses,
    )


def test_echo_is_retried_once_then_treated_as_empty():
    agent = _agent()
    assert _empty_nudge_echo_action(agent, _EMPTY_TOOL_RESPONSE_NUDGE) == "retry"
    assert agent._empty_response_retry_hint == _NUDGE_ECHO_RETRY_HINT
    assert agent._current_streamed_assistant_text == ""
    assert len(agent.statuses) == 1
    assert _empty_nudge_echo_action(agent, NARRATED_ECHO) == "empty"


def test_echo_of_the_re_ask_hint_is_treated_as_empty():
    """A small model that echoed the nudge can echo the re-ask hint next (llama3.2:1b did, without
    the "[System:" frame); that reply must not be published either."""
    agent = _agent()
    assert _empty_nudge_echo_action(agent, _EMPTY_TOOL_RESPONSE_NUDGE) == "retry"
    hint_echo = _NUDGE_ECHO_RETRY_HINT.strip("[]").replace("\n", " ") + "\n\nYou are asking to read notes.txt."
    assert _empty_nudge_echo_action(agent, hint_echo) == "empty"
    assert _NUDGE_ECHO_HINT_HEAD in _NUDGE_ECHO_RETRY_HINT.casefold()


def test_echo_match_ignores_case_and_line_wrapping():
    wrapped = "  you just executed TOOL CALLS\nbut returned  an empty response, so here is my plan."
    assert _empty_nudge_echo_action(_agent(), wrapped) == "retry"


@pytest.mark.parametrize("reply", [ANSWER, "", None])
def test_real_or_empty_reply_is_kept(reply):
    agent = _agent()
    assert _empty_nudge_echo_action(agent, reply) == "keep"
    assert agent._empty_response_retry_hint is None
    assert agent._current_streamed_assistant_text == "streamed echo"


def test_quoting_the_wording_without_a_nudge_this_turn_is_kept():
    agent = _agent(nudged=False)
    assert _empty_nudge_echo_action(agent, NARRATED_ECHO) == "keep"
    assert agent._empty_response_retry_hint is None


THEN_HINT = "verbatim echo, then an echo of the re-ask hint"


@pytest.mark.parametrize("echo", [_EMPTY_TOOL_RESPONSE_NUDGE, NARRATED_ECHO, THEN_HINT],
                         ids=["verbatim", "narrated", "then-hint"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_echoed_nudge_never_becomes_the_answer(tmp_path, monkeypatch, echo, stream):
    """tool call -> empty reply (nudged) -> echo of the nudge [-> echo of the re-ask hint] -> real
    answer: the user gets the answer, no echo reaches the result, the stored transcript or the display."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("auxiliary:\n  title_generation:\n    enabled: false\n")
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_read import transcript_rows

    stages = ["tool", "empty", "echo", "answer"]
    hint_echo = _NUDGE_ECHO_RETRY_HINT.strip("[]") + "\n\nYou are asking to read the notes.txt file."
    if echo == THEN_HINT:
        echo, stages = _EMPTY_TOOL_RESPONSE_NUDGE, ["tool", "empty", "echo", "hint", "answer"]
    replies = {"echo": echo, "hint": hint_echo, "answer": ANSWER}  # "tool" and "empty" send no text
    requests: list = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request["messages"])
            stage = stages.pop(0)
            message: dict = {"role": "assistant", "content": replies.get(stage, "")}
            finish = "stop"
            if stage == "tool":
                message["tool_calls"] = [{"id": "call_notes_1", "type": "function",
                                          "function": {"name": "read_notes", "arguments": "{}"}}]
                finish = "tool_calls"
            response = {
                "id": "nudge-echo", "model": "test-model", "created": 0,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
            self.send_response(200)
            if request.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for call in message.get("tool_calls", []):
                    call["index"] = 0
                chunk = {**response, "choices": [{"index": 0, "delta": message, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish}]
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            else:
                body = json.dumps(response).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        agent = AIAgent(
            model="test-model", provider="openai-compat", api_key="test-key",
            base_url=f"http://127.0.0.1:{server.server_port}/v1", enabled_toolsets=[],
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, max_iterations=10,
        )
        agent._disable_streaming = not stream
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.tool_delay = 0
        agent.session_id = "nudge-echo"
        agent._session_db = agent.persistence = open_persistence(profile_scope(home=tmp_path))
        agent.tools = [{"type": "function", "function": {
            "name": "read_notes", "description": "Read notes.txt",
            "parameters": {"type": "object", "properties": {}},
        }}]
        agent.valid_tool_names = {"read_notes"}
        monkeypatch.setattr("tools.calls.handle_function_call", lambda *a, **kw: "1|The release is on Friday")
        try:
            result = agent.run_conversation("Read notes.txt and summarize it.")

            assert result["final_response"] == ANSWER
            assert not stages
            # The echo was re-asked with the request-tail hint; the nudge before it likewise.
            assert _EMPTY_TOOL_RESPONSE_NUDGE in json.dumps(requests[2][-1])
            assert _NUDGE_ECHO_RETRY_HINT in json.dumps(requests[3][-1])
            assert not any(m.get("role") == "assistant" for m in requests[3][len(requests[2]):])
            stored = transcript_rows(agent._session_db, agent.session_id)
            for history in (result["messages"], stored):
                serialized = json.dumps(history, default=str)
                assert "returned an empty response" not in serialized
                assert _NUDGE_ECHO_RETRY_HINT not in serialized
                assert "repeated an internal retry instruction" not in serialized
            assert agent._empty_response_retry_hint is None
        finally:
            agent.client.close()
            agent._session_db.close()
            server.shutdown()
            thread.join(timeout=5)
