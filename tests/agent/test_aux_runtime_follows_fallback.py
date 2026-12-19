"""Same-turn auxiliary calls follow a provider fallback of the main agent.

The turn publishes the main runtime (``set_runtime_main``) once, at turn start, and the
ContextVar-only ``auto`` auxiliary consumers (``vision_analyze``, smart approval) resolve
their backend from it. When the primary hits its quota mid-turn, ``try_activate_fallback``
moves the main loop to the next provider, but the published runtime kept naming the primary:
for the rest of the turn every vision/approval call went back to the exhausted provider and
failed, while the chat itself carried on on the fallback.

(The in-agent context compressor is not one of those consumers: fallback already rebinds it
and its summary call passes an explicit ``main_runtime``, so it followed the fallback before
this fix and is not what this file pins.)

Real ``AIAgent``, real fallback activation and the real auxiliary ladder, against a temp
``HERMES_HOME`` and loopback OpenAI-compatible endpoints, per the resolution-chain E2E rule
in ``agent/AGENTS.md``. Each endpoint records the bearer key and model it was hit with, so
the assertions are on the user-visible routing contract, not on the ContextVar write.
"""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest
import hermes_yaml as yaml



@pytest.fixture
def endpoints(monkeypatch):
    """Two loopback chat-completions endpoints: primary and fallback, recording hits."""
    from agent.auxiliary_client import shutdown_cached_clients

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    hits = {"primary": [], "fallback": [], "second": []}
    servers = []

    def make(name):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                hits[name].append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "model": payload.get("model"),
                    "has_image": "image_url" in json.dumps(payload.get("messages")),
                })
                body = json.dumps({
                    "id": "chatcmpl-test", "created": 1, "model": payload.get("model"),
                    "object": "chat.completion",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "APPROVE"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01},
                         daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/v1"

    urls = {name: make(name) for name in hits}
    shutdown_cached_clients()
    try:
        yield urls, hits
    finally:
        shutdown_cached_clients()
        for server in servers:
            server.shutdown()
            server.server_close()


@pytest.fixture
def agent(tmp_path, monkeypatch, endpoints):
    urls, _hits = endpoints
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "custom", "default": "primary-model",
                  "base_url": urls["primary"]},
        "auxiliary": {task: {"provider": "auto"} for task in ("approval", "vision")},
    }), encoding="utf-8")
    from run_agent import AIAgent

    a = AIAgent(
        provider="custom", model="primary-model", base_url=urls["primary"],
        api_key="primary-key", enabled_toolsets=[], quiet_mode=True,
        skip_context_files=True, skip_memory=True, save_trajectories=False,
        fallback_model=[
            {"provider": "custom", "model": "fallback-model",
             "base_url": urls["fallback"], "api_key": "fallback-key"},
            {"provider": "custom", "model": "second-model",
             "base_url": urls["second"], "api_key": "second-key"},
        ],
    )
    yield a
    a.client.close()


@pytest.fixture
def published(agent):
    """Turn start: publish the primary runtime, undone afterwards like the turn does."""
    from agent import auxiliary_client as aux
    from agent.turn_context import _publish_runtime_main

    _publish_runtime_main(agent)
    yield
    aux.clear_runtime_main()
    aux.shutdown_cached_clients()


def _chat(hits, name):
    """Chat-completions hits only; context-length probes also POST to the endpoint."""
    return [h for h in hits[name] if h["path"].endswith("/chat/completions") and h["model"]]


def _approve():
    from agent import auxiliary_client as aux

    return aux.call_llm(task="approval",
                        messages=[{"role": "user", "content": "rm -rf build/"}])


def test_approval_and_vision_after_mid_turn_fallback_hit_the_fallback(agent, endpoints, published, tmp_path):
    from agent.error_classifier import FailoverReason
    from tools.vision_tools import vision_analyze_tool

    _urls, hits = endpoints
    # Same turn, before the failure: approval goes to the primary (and caches its client).
    assert _approve().choices[0].message.content == "APPROVE"
    assert [(h["model"], h["auth"]) for h in _chat(hits, "primary")] == [
        ("primary-model", "Bearer primary-key")]

    # Mid-turn quota failure: the main loop falls back to the next provider.
    assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
    assert (agent.model, agent.api_key) == ("fallback-model", "fallback-key")

    # The same turn's approval and vision calls follow it — endpoint, key and model —
    # and the client cached on the primary before failover is not reused.
    assert _approve().choices[0].message.content == "APPROVE"
    from PIL import Image
    pixel = tmp_path / "pixel.png"
    Image.new("RGB", (8, 8), "red").save(pixel)
    result = json.loads(asyncio.run(vision_analyze_tool(str(pixel), "What is in this image?")))
    assert result["success"] is True
    assert [(h["model"], h["auth"], h["has_image"]) for h in _chat(hits, "fallback")] == [
        ("fallback-model", "Bearer fallback-key", False),
        ("fallback-model", "Bearer fallback-key", True),
    ]
    assert len(_chat(hits, "primary")) == 1  # nothing went back to the exhausted provider


def test_each_hop_down_the_chain_is_followed(agent, endpoints, published):
    from agent.error_classifier import FailoverReason

    _urls, hits = endpoints
    assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
    _approve()
    assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
    _approve()
    assert [(h["model"], h["auth"]) for h in _chat(hits, "fallback")] == [
        ("fallback-model", "Bearer fallback-key")]
    assert [(h["model"], h["auth"]) for h in _chat(hits, "second")] == [
        ("second-model", "Bearer second-key")]
    assert _chat(hits, "primary") == []


def test_a_bind_the_caller_may_still_refuse_leaves_the_runtime(agent, endpoints, published):
    """A voice turn binds with ``commit_pool_choice=False`` and may put the main model back."""
    from agent.route_binding import bind_route_entry

    urls, hits = endpoints
    entry = {"provider": "custom", "model": "voice-model",
             "base_url": urls["fallback"], "api_key": "voice-key"}
    assert bind_route_entry(agent, entry, "custom", "voice-model",
                            commit_pool_choice=False) is not None
    assert agent.model == "voice-model"
    _approve()
    assert [(h["model"], h["auth"]) for h in _chat(hits, "primary")] == [
        ("primary-model", "Bearer primary-key")]
    assert _chat(hits, "fallback") == []
