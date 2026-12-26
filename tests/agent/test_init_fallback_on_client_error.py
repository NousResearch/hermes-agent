"""Regression for #157305: a primary whose client construction raises at ``AIAgent.__init__``
(a process provider plugin that can no longer import its SDK) walks ``fallback_providers``
instead of failing every turn, whichever wire the fallback rung speaks."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import providers as _providers
from providers.base import ProviderProfile

_ANSWER = "FALLBACK-ANSWER"


def _openai_stream() -> bytes:
    chunks = [{"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
              for delta, finish in (({"role": "assistant", "content": _ANSWER}, None), ({}, "stop"))]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def _anthropic_stream() -> bytes:
    start = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
             "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}
    events = [("message_start", {"type": "message_start", "message": start}),
              ("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "text", "text": ""}}),
              ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                       "delta": {"type": "text_delta", "text": _ANSWER}}),
              ("content_block_stop", {"type": "content_block_stop", "index": 0}),
              ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                 "usage": {"output_tokens": 1}}),
              ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


class _Fallback(BaseHTTPRequestHandler):
    turns: list = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if "messages" in req:  # metadata probes also POST
            type(self).turns.append((self.path.rsplit("/", 1)[-1], req.get("model")))
        if not req.get("stream"):
            self.send_response(404)
            self.end_headers()
            return
        body = _anthropic_stream() if self.path.endswith("/messages") else _openai_stream()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


class _MissingSdkProfile(ProviderProfile):
    def create_client(self, **kwargs):
        raise ModuleNotFoundError("No module named 'directsdk'")


@pytest.fixture()
def fallback_url():
    _Fallback.turns = []
    srv = HTTPServer(("127.0.0.1", 0), _Fallback)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture()
def broken_process_provider():
    _providers._discover_providers()
    snapshot = (dict(_providers._REGISTRY), dict(_providers._ALIASES), _providers._PROVIDER_LIST_CACHE)
    _providers.register_provider(_MissingSdkProfile(
        name="directsdk-test", auth_type="external_process", base_url="process://directsdk-test"))
    yield "directsdk-test"
    _providers._REGISTRY.clear()
    _providers._REGISTRY.update(snapshot[0])
    _providers._ALIASES.clear()
    _providers._ALIASES.update(snapshot[1])
    _providers._PROVIDER_LIST_CACHE = snapshot[2]


def _agent(provider, fallback_model):
    from run_agent import AIAgent

    return AIAgent(
        provider=provider, model="primary-model", api_key="process", base_url="process://directsdk-test",
        acp_command="directsdk-cli", fallback_model=fallback_model, max_iterations=2, enabled_toolsets=[],
        quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False, platform="cli",
    )


@pytest.mark.parametrize("api_mode, path, endpoint", [
    ("chat_completions", "completions", "/v1"),
    # The reviewer's case on #157775: an Anthropic-wire rung needs the native client (and its key in
    # the primary-runtime snapshot), not an OpenAI client on the rung's URL.
    ("anthropic_messages", "messages", "/anthropic"),
])
def test_a_primary_whose_client_cannot_be_built_answers_from_the_fallback(
        broken_process_provider, fallback_url, api_mode, path, endpoint):
    agent = _agent(broken_process_provider, [{
        "provider": "custom", "model": "fallback-model", "base_url": fallback_url + endpoint,
        "api_key": "fb-key", "api_mode": api_mode}])
    assert (agent.provider, agent.model, agent.api_mode, agent._fallback_activated) == (
        "custom", "fallback-model", api_mode, True)
    notes = []
    agent.status_callback = lambda *event: notes.append(event)

    result = agent.run_conversation("hello", conversation_history=[], task_id="t")

    assert result["final_response"] == _ANSWER
    assert _Fallback.turns == [(path, "fallback-model")]
    # The user sees which provider answered, before it does.
    assert any("directsdk-test/primary-model unavailable; using custom/fallback-model" in str(n) for n in notes), notes


def test_a_rung_that_resolves_but_cannot_build_is_skipped_for_the_next(
        broken_process_provider, fallback_url, monkeypatch):
    """An Anthropic-wire rung whose SDK is missing resolves, then fails building its native client: the
    next rung answers instead of the whole startup failing."""
    import agent.anthropic_adapter as adapter

    monkeypatch.setattr(adapter, "_anthropic_sdk", None)  # the SDK is not installed
    agent = _agent(broken_process_provider, [
        {"provider": "custom", "model": "anthropic-rung", "base_url": fallback_url + "/anthropic",
         "api_key": "fb-key", "api_mode": "anthropic_messages"},
        {"provider": "custom", "model": "fallback-model", "base_url": fallback_url + "/v1",
         "api_key": "fb-key", "api_mode": "chat_completions"}])

    assert agent.run_conversation("hello", conversation_history=[], task_id="t")["final_response"] == _ANSWER
    assert _Fallback.turns == [("completions", "fallback-model")]


def test_without_a_usable_fallback_the_primary_client_error_still_surfaces(broken_process_provider):
    with pytest.raises(RuntimeError, match="directsdk"):
        _agent(broken_process_provider, None)
