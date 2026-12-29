"""The latched compression fallback must summarize with the key the main agent sends now (#138469).

After the aux summary model fails, the summary call is pinned to the main route. The compressor
carries its own copy of that route's key, and pool rotation moved only the agent's copy: Anthropic
revokes the rotated OAuth token, so every later compaction 401'd while the main loop kept working.

Driven end to end: real ``ContextCompressor`` -> real ``call_llm`` -> a loopback server that answers
the rotated-away token with Anthropic's revoked-token 401, against the test's temporary HERMES_HOME.
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import anthropic_adapter
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import _refresh_main_credential
from run_agent import AIAgent

# Shape prefixes only, assembled at runtime: never a real credential.
OLD = "sk-ant-" + "oat01-rotated-away-test-only"
NEW = "sk-ant-" + "oat01-live-after-rotation-test-only"
TURNS = [{"role": "user", "content": "please refactor module foo " * 5},
         {"role": "assistant", "content": "done refactoring foo " * 5}]
SUMMARY = "## Goal\nrefactor foo " + "x " * 40


def _sse(events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def _anthropic_reply(model, stream):
    if not stream:
        return "application/json", json.dumps({
            "id": "msg_t", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": SUMMARY}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 5}}).encode()
    return "text/event-stream", _sse([
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_t", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": SUMMARY}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": 5}}),
        ("message_stop", {"type": "message_stop"}),
    ])


def _chat_reply(model, stream):
    if not stream:
        return "application/json", json.dumps({
            "id": "c", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": SUMMARY}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}).encode()
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": model}
    return "text/event-stream", "".join(f"data: {json.dumps(c)}\n\n" for c in (
        dict(chunk, choices=[{"index": 0, "delta": {"role": "assistant", "content": SUMMARY}, "finish_reason": None}]),
        dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    )).encode() + b"data: [DONE]\n\n"


@pytest.fixture
def wire():
    """Loopback Anthropic + OpenAI-compatible endpoint; records (path, credential, model) per request."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
            auth = self.headers.get("authorization") or self.headers.get("x-api-key") or ""
            who = "NEW" if NEW in auth else "OLD" if OLD in auth else "other"
            seen.append((self.path, who, body.get("model")))
            if self.path.endswith("/chat/completions"):
                ctype, raw, code = *_chat_reply(body.get("model"), body.get("stream")), 200
            elif who == "NEW":
                ctype, raw, code = *_anthropic_reply(body.get("model"), body.get("stream")), 200
            else:
                ctype, code = "application/json", 401
                raw = json.dumps({"type": "error", "error": {
                    "type": "authentication_error", "message": "OAuth access token has been revoked."}}).encode()
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(root=f"http://127.0.0.1:{server.server_port}", seen=seen)
    server.shutdown()
    server.server_close()


def _latched_compressor(base_url):
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=200000):
        compressor = ContextCompressor(
            model="claude-opus-5-5", provider="anthropic", base_url=base_url, api_key=OLD,
            api_mode="anthropic_messages", quiet_mode=True, summary_model_override="aux-model",
        )
    compressor._fallback_to_main_for_compression(Exception("Error code: 403 quota"), "failed", failed_model="aux-model")
    return compressor


def _rotated_agent(compressor, base_url):
    """A native Anthropic agent that a real 401 rotated from pool entry ``first`` (OLD) to ``second`` (NEW).

    The compaction runs after the 5-minute 401 bench on ``first`` elapsed, so the persisted pool lists
    ``first`` as available again: the pre-compression refresh must not hand its revoked token back.
    """
    from agent.credential_pool import load_pool

    auth = Path(os.environ["HERMES_HOME"], "auth.json")
    auth.write_text(json.dumps({"credential_pool": {"anthropic": [
        {"id": seat, "label": seat, "auth_type": "oauth", "priority": priority, "source": "manual",
         "access_token": key, "base_url": base_url}
        for priority, (seat, key) in enumerate([("first", OLD), ("second", NEW)])
    ]}}), encoding="utf-8")
    pool = load_pool("anthropic")
    assert pool.select().id == "first"
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.api_mode = "anthropic", "claude-opus-5-5", "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = base_url
    agent.api_key = agent._anthropic_api_key = OLD
    agent._is_anthropic_oauth, agent._oauth_1m_beta_disabled = True, False
    agent._credential_pool, agent._credential_pool_entry_id = pool, "first"
    agent._anthropic_client = anthropic_adapter.build_anthropic_client(OLD, base_url)
    agent.context_compressor = compressor
    rotated = pool.mark_exhausted_and_rotate(status_code=401, api_key_hint=OLD, credential_id="first")
    assert rotated.id == "second" and agent._swap_credential(rotated) is True
    store = json.loads(auth.read_text(encoding="utf-8-sig"))
    for row in store["credential_pool"]["anthropic"]:
        if row["id"] == "first":
            row["last_status_at"] -= 6 * 60  # the 401 bench has run out by the time compaction runs
    auth.write_text(json.dumps(store), encoding="utf-8")
    return agent


@pytest.mark.parametrize("compressor_path, expected", [
    ("/anthropic", {"NEW"}),        # same route as the agent: the live key goes out, the summary lands
    ("/gw/anthropic", {"OLD"}),     # a compressor on another endpoint keeps its own key
])
def test_latched_summary_after_pool_rotation_sends_the_live_key(wire, compressor_path, expected):
    compressor = _latched_compressor(wire.root + compressor_path)
    agent = _rotated_agent(compressor, wire.root + "/anthropic")

    _refresh_main_credential(agent)  # the pre-compression step of every compaction, real refresh included
    summary = compressor._generate_summary(TURNS)

    assert (agent._credential_pool_entry_id, agent._anthropic_api_key) == ("second", NEW)
    assert {who for _path, who, _model in wire.seen} == expected
    assert bool(summary) is (expected == {"NEW"})
    agent._anthropic_client.close()


def test_access_error_on_the_pinned_main_route_hands_back_to_auxiliary_compression(wire):
    """A dead main route must not stay pinned: the next attempt uses the configured auxiliary.compression."""
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        f"auxiliary:\n  compression:\n    provider: custom\n    base_url: {wire.root}/v1\n"
        f"    api_key: aux-test-key\n    model: aux-fixed-model\n", encoding="utf-8")
    compressor = _latched_compressor(wire.root + "/anthropic")

    assert compressor._generate_summary(TURNS) is None  # pinned main route: OLD is revoked
    compressor._clear_compression_failure_cooldown()     # the failure cooldown elapses
    summary = compressor._generate_summary(TURNS)

    assert summary
    assert wire.seen[-1][0].endswith("/chat/completions") and wire.seen[-1][2] == "aux-fixed-model"
