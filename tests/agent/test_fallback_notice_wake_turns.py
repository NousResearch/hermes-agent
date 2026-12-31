"""Background wake turns and the model fallback notice (#137738).

A wake turn (no user message: a finished process, a plugin's scheduled check) shows no switch
notice, since most end silent and an outage would post one per wake. A hidden switch is never an
undisclosed one: when the fallback is still serving the next turn the user sends, that turn
announces it before it runs. Driven through real ``run_conversation`` turns against a loopback
provider whose primary model answers 402 (a quota failure keeps the fallback across turns).
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from run_agent import AIAgent

WAKE = "internal_notification"


class _Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body.get("model")
        if self.path.endswith("/chat/completions"):
            self.server.inference_calls.append(model)
        if model == "primary-model" and not self.server.primary_available:
            data = json.dumps({"error": {"message": "Insufficient credits", "type": "billing_error",
                                         "code": "insufficient_quota"}}).encode()
            self.send_response(402)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
        data = b"".join(b"data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 0,
                                                "model": body.get("model"), **c}).encode() + b"\n\n"
                        for c in chunks) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def agent_and_notices():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    server.inference_calls = []
    server.primary_available = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    shown = []
    agent = AIAgent(
        model="primary-model", provider="custom", base_url=url, api_key="k", api_mode="chat_completions",
        fallback_model={"provider": "custom", "model": "backup-model", "base_url": url, "api_key": "k",
                        "api_mode": "chat_completions"},
        enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
        status_callback=lambda kind, text: shown.append(str(text)),
    )
    agent.compression_enabled = False
    yield agent, shown, server
    server.shutdown()
    server.server_close()


def _turn(agent, shown, kind=None):
    shown.clear()
    kwargs = {"persist_user_display_kind": kind} if kind else {}
    result = agent.run_conversation("check in", conversation_history=[], **kwargs)
    assert result.get("final_response") == "ok"
    return [line for line in shown if "Model fallback" in line or "Primary model restored" in line]


def test_wake_turns_stay_quiet_and_the_next_user_turn_discloses_the_fallback(agent_and_notices):
    agent, shown, _ = agent_and_notices
    assert _turn(agent, shown, WAKE) == []
    assert _turn(agent, shown, WAKE) == []
    # The quota cooldown keeps the backup serving: the user's turn is told before it runs, once.
    notices = _turn(agent, shown)
    assert len(notices) == 1 and "backup-model" in notices[0] and "Insufficient credits" in notices[0]
    assert _turn(agent, shown) == []


def test_wake_turn_after_cooldown_posts_no_restore_or_switch_chatter(agent_and_notices):
    agent, shown, _ = agent_and_notices
    assert _turn(agent, shown, WAKE) == []
    agent._rate_limited_until = 0  # cooldown over: the next turn retries the (still failing) primary
    assert _turn(agent, shown, WAKE) == []
    agent._rate_limited_until = 0
    # A user turn retrying the primary sees the switch it causes, and no restore line for a switch
    # it never saw.
    notices = _turn(agent, shown)
    assert len(notices) == 1 and notices[0].startswith("⚠️ Model fallback")


def test_primary_recovery_requires_a_usable_reply(agent_and_notices):
    agent, shown, server = agent_and_notices
    _turn(agent, shown)
    agent._rate_limited_until = 0
    notices = _turn(agent, shown)
    assert not any("Primary model restored" in notice for notice in notices)
    assert agent._rate_limit_backoff_count == 2
    agent._rate_limited_until = 0
    server.primary_available = True
    server.inference_calls.clear()
    notices = _turn(agent, shown)
    assert server.inference_calls == ["primary-model"]
    assert len(notices) == 1 and "Primary model restored" in notices[0]
    assert agent._rate_limit_backoff_count == 0


def test_removed_active_fallback_is_not_called(agent_and_notices):
    from gateway.run import GatewayRunner

    agent, shown, server = agent_and_notices
    _turn(agent, shown)
    assert server.inference_calls[-1] == "backup-model"
    GatewayRunner._apply_fallback_chain_to_agent(agent, [])
    server.inference_calls.clear()
    result = agent.run_conversation("new request", conversation_history=[])
    assert result["failed"] and result["api_calls"] == 0
    assert "no configured fallback is eligible" in result["error"]
    assert server.inference_calls == []


def test_all_configured_fallbacks_blocked_fails_before_inference(agent_and_notices):
    """When every configured fallback is still in the chain but ineligible (e.g. rejected
    or pool-exhausted), turn start fails closed with zero inference calls."""
    from types import SimpleNamespace

    agent, shown, server = agent_and_notices
    _turn(agent, shown)
    assert server.inference_calls[-1] == "backup-model"

    # Active fallback remains configured, but its model is now entitlement-rejected.
    agent._entitlement_rejected_models = {("custom", "backup-model")}
    server.inference_calls.clear()
    result = agent.run_conversation("new request", conversation_history=[])
    assert result["failed"] and result["api_calls"] == 0
    assert "no configured fallback is eligible" in result["error"]
    assert server.inference_calls == []

    # Same fail-closed check when the active fallback's matching credential pool is exhausted.
    agent._entitlement_rejected_models = set()
    agent._credential_pool = SimpleNamespace(
        provider="custom",
        has_credentials=lambda: True,
        has_available=lambda **_: False,
        next_available_at=lambda **_: None,
    )
    server.inference_calls.clear()
    result = agent.run_conversation("new request", conversation_history=[])
    assert result["failed"] and result["api_calls"] == 0
    assert "no configured fallback is eligible" in result["error"]
    assert server.inference_calls == []


def test_hidden_wake_fallback_promotion_discloses_promoted_route(monkeypatch):
    """A hidden wake turn on C followed by a visible turn that promotes to B must emit
    a single promotion notice naming B (not replay the stale held C notice)."""
    from types import SimpleNamespace

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    server.inference_calls = []
    server.primary_available = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    shown = []
    b_available = False

    def _fake_route_pool(provider, base_url=None, requested_provider=None):
        if provider == "custom" and base_url and base_url.endswith("/b/v1"):
            return SimpleNamespace(
                provider="custom",
                has_credentials=lambda: True,
                has_available=lambda **_: b_available,
                next_available_at=lambda **_: None,
            )
        return None

    monkeypatch.setattr("agent.custom_entry_pool.load_route_pool", _fake_route_pool)
    chain = [
        {"provider": "custom", "model": "backup-b", "base_url": f"http://127.0.0.1:{server.server_port}/b/v1",
         "api_key": "k", "api_mode": "chat_completions"},
        {"provider": "custom", "model": "backup-c", "base_url": f"http://127.0.0.1:{server.server_port}/c/v1",
         "api_key": "k", "api_mode": "chat_completions"},
    ]
    agent = AIAgent(
        model="primary-model", provider="custom", base_url=url, api_key="k", api_mode="chat_completions",
        fallback_model=chain,
        enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
        status_callback=lambda kind, text: shown.append(str(text)),
    )
    agent.compression_enabled = False
    try:
        # Turn 1 (wake): primary 402 -> B is blocked (pool exhausted) -> activates C quietly.
        agent._entitlement_rejected_models = {("custom", "backup-b")}
        assert _turn(agent, shown, WAKE) == []
        assert agent.model == "backup-c"
        assert "backup-c" in (agent._hidden_fallback_notice or "")

        # B becomes eligible again while primary remains in cooldown.
        agent._entitlement_rejected_models = set()
        b_available = True
        server.inference_calls.clear()

        # Turn 2 (visible): promotes C -> B and discloses B once (stale C notice is replaced).
        notices = _turn(agent, shown)
        assert server.inference_calls == ["backup-b"]
        assert agent.model == "backup-b"
        assert len(notices) == 1
        assert "backup-b" in notices[0] and "switching from backup-c" in notices[0]
        assert "Insufficient credits" not in notices[0]
        assert agent._hidden_fallback_notice is None

        # Next visible turn stays quiet while B continues serving.
        assert _turn(agent, shown) == []
    finally:
        server.shutdown()
        server.server_close()


def test_wake_promotion_updates_held_notice_to_promoted_route(monkeypatch):
    """If promotion C -> B occurs on a background wake turn, the held notice is updated
    to name B so the next visible user turn discloses B rather than stale C."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    server.inference_calls = []
    server.primary_available = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    shown = []
    chain = [
        {"provider": "custom", "model": "backup-b", "base_url": f"http://127.0.0.1:{server.server_port}/b/v1",
         "api_key": "k", "api_mode": "chat_completions"},
        {"provider": "custom", "model": "backup-c", "base_url": f"http://127.0.0.1:{server.server_port}/c/v1",
         "api_key": "k", "api_mode": "chat_completions"},
    ]
    agent = AIAgent(
        model="primary-model", provider="custom", base_url=url, api_key="k", api_mode="chat_completions",
        fallback_model=chain,
        enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
        status_callback=lambda kind, text: shown.append(str(text)),
    )
    agent.compression_enabled = False
    try:
        agent._entitlement_rejected_models = {("custom", "backup-b")}
        assert _turn(agent, shown, WAKE) == []
        assert agent.model == "backup-c"

        # B becomes eligible and a second wake turn promotes C -> B silently.
        agent._entitlement_rejected_models = set()
        server.inference_calls.clear()
        assert _turn(agent, shown, WAKE) == []
        assert server.inference_calls == ["backup-b"]
        assert agent.model == "backup-b"
        assert "backup-b" in (agent._hidden_fallback_notice or "")

        # Next visible turn surfaces the held notice naming B.
        notices = _turn(agent, shown)
        assert len(notices) == 1
        assert "backup-b" in notices[0] and "switching from backup-c" in notices[0]
    finally:
        server.shutdown()
        server.server_close()
