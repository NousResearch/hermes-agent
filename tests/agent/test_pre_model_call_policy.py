"""``pre_model_call_policy``: a plugin decides each provider attempt before it is sent."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

from agent.turn_api_call import MODEL_POLICY_BLOCK_EXIT_REASON

BLOCK_MSG = "Blocked by policy: no follow-up after a tool result."


class _Provider(BaseHTTPRequestHandler):
    """First request asks for a tool call; every later one answers in text."""

    requests: list = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if "messages" in req:  # not a model-metadata probe
            type(self).requests.append((self.server.server_address[1], req))
        if len(type(self).requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}
            finish = "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": "MODEL-ANSWER"}, "stop"
        body = json.dumps({"id": "m", "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                           "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def providers():
    """A primary and a fallback endpoint sharing one request log."""
    _Provider.requests = []
    servers = [HTTPServer(("127.0.0.1", 0), _Provider) for _ in range(2)]
    for srv in servers:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield [f"http://127.0.0.1:{srv.server_address[1]}/v1" for srv in servers]
    for srv in servers:
        srv.shutdown()


def _policy(seen):
    """Allow everything except a request whose transcript ends with a tool result."""

    def invoke(hook, **kw):
        if hook != "pre_model_call_policy":
            return []
        seen.append(kw)
        return [{"action": "block", "message": BLOCK_MSG}] if kw["last_message_role"] == "tool" else []

    return invoke


def test_denial_after_a_tool_result_stops_the_second_request_with_no_fallback(providers, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from run_agent import AIAgent

    primary, fallback = providers
    seen: list = []
    agent = AIAgent(
        api_key="k", base_url=primary, provider="openai-compat", model="test-model", max_iterations=4,
        enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
        save_trajectories=False, platform="cli", session_id="s-policy",
        fallback_model=[{"provider": "custom", "model": "fb", "base_url": fallback, "api_key": "k"}],
    )
    agent._disable_streaming = True  # the stub answers plain JSON
    with patch("hermes_cli.plugins.has_hook", side_effect=lambda hook: hook == "pre_model_call_policy"), \
            patch("hermes_cli.plugins.invoke_hook", side_effect=_policy(seen)):
        result = agent.run_conversation("use the tool", conversation_history=[], task_id="t")

    assert len(_Provider.requests) == 1  # the first call went out; the denied one never reached a model
    assert result["final_response"] == BLOCK_MSG and result["failed"] is True
    assert result["turn_exit_reason"] == MODEL_POLICY_BLOCK_EXIT_REASON
    assert [(s["call_kind"], s["last_message_role"]) for s in seen] == [("conversation", "user"),
                                                                       ("conversation", "tool")]
    assert seen[0]["session_id"] == "s-policy" and seen[0]["base_url_host"] == "127.0.0.1"
    assert not any("content" in key or key == "messages" for key in seen[0])  # metadata only


def test_auxiliary_summary_follows_the_same_policy(providers, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"auxiliary:\n  compression: {{provider: custom, base_url: '{providers[0]}', api_key: k, model: m}}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from agent.auxiliary_client import call_llm
    from hermes_cli.middleware import ModelCallDenied

    seen: list = []
    deny_aux = lambda hook, **kw: (seen.append(kw) or [{"action": "block", "message": "no summaries"}]
                                   if hook == "pre_model_call_policy" else [])
    with patch("hermes_cli.plugins.has_hook", side_effect=lambda hook: hook == "pre_model_call_policy"), \
            patch("hermes_cli.plugins.invoke_hook", side_effect=deny_aux):
        with pytest.raises(ModelCallDenied, match="no summaries"):
            call_llm("compression", messages=[{"role": "user", "content": "summarize"}])
    assert _Provider.requests == []
    assert [(s["call_kind"], s["aux_task"]) for s in seen] == [("auxiliary", "compression")]
