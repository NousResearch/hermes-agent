"""Shared native Anthropic SDK client teardown on ``release_clients()`` / ``close()``.

The native Anthropic client is kept on ``agent._anthropic_client`` (unlike the OpenAI-wire
client on ``agent.client``). Neither cache eviction (``release_clients()``) nor hard agent
teardown (``close()``) owned it, so teardown left the reference and its httpx pool for GC to
release (when that happens to the retained object is not established here).
"""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.prompt_cache_clock import context_witness
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, _Budget, _Run
from run_agent import AIAgent


class _FakeAnthropicClient:
    def __init__(self, raises: bool = False):
        self.close_calls = 0
        self._raises = raises

    def close(self):
        self.close_calls += 1
        if self._raises:
            raise RuntimeError("anthropic client already dead")


def _bare_agent(session_id: str) -> AIAgent:
    """Minimal agent shell exercising release_clients()/close() without a real build."""
    agent = AIAgent.__new__(AIAgent)
    agent.session_id = session_id
    agent.client = None
    agent._active_children_lock = threading.Lock()
    agent._active_children = set()
    agent._end_session_on_close = False
    agent._session_messages = ["retained"]
    return agent


def test_release_clients_retires_shared_anthropic_client(monkeypatch):
    """Cache eviction shuts the Anthropic pool's sockets down but does not hard-close the
    client from the gateway memory-manager thread (same rule as the shared OpenAI client)."""
    agent = _bare_agent("test-anthropic-evict")
    anthropic_client = _FakeAnthropicClient()
    agent._anthropic_client = anthropic_client
    force_closed = MagicMock(return_value=2)
    monkeypatch.setattr(agent, "_force_close_tcp_sockets", force_closed, raising=False)

    agent.release_clients()
    agent.release_clients()

    force_closed.assert_called_once_with(anthropic_client)
    assert anthropic_client.close_calls == 0
    assert agent._anthropic_client is None


def test_agent_close_closes_shared_anthropic_client(monkeypatch):
    agent = _bare_agent("test-anthropic-close")
    anthropic_client = _FakeAnthropicClient()
    agent._anthropic_client = anthropic_client
    force_closed = MagicMock(return_value=1)
    monkeypatch.setattr(agent, "_force_close_tcp_sockets", force_closed, raising=False)
    monkeypatch.setattr("agent.client_lifecycle.cleanup_vm", lambda _task_id: None)
    monkeypatch.setattr("agent.client_lifecycle.cleanup_browser", lambda _task_id: None)

    agent.close()
    agent.close()

    force_closed.assert_called_once_with(anthropic_client)
    assert anthropic_client.close_calls == 1
    assert agent._anthropic_client is None


def test_close_clears_shared_anthropic_client_when_close_raises(monkeypatch):
    agent = _bare_agent("test-anthropic-close-raises")
    anthropic_client = _FakeAnthropicClient(raises=True)
    agent._anthropic_client = anthropic_client
    monkeypatch.setattr(agent, "_force_close_tcp_sockets", MagicMock(return_value=0), raising=False)
    monkeypatch.setattr("agent.client_lifecycle.cleanup_vm", lambda _task_id: None)
    monkeypatch.setattr("agent.client_lifecycle.cleanup_browser", lambda _task_id: None)

    agent.close()

    assert anthropic_client.close_calls == 1
    assert agent._anthropic_client is None


def _start_blocked_warmer_send(agent: AIAgent, client: _FakeAnthropicClient):
    """Arm a real warmer and start a keep-alive send that blocks until the test releases it."""
    entered, release = threading.Event(), threading.Event()
    agent.provider = "anthropic"
    agent.model = "claude-opus-4-7"
    agent.base_url = "https://api.anthropic.com"
    agent.api_mode = "anthropic_messages"
    agent.api_key = ""
    agent.log_prefix = ""
    agent._anthropic_client = client

    warmer = PromptCacheWarmer(agent)
    agent._prompt_cache_warmer = warmer
    now = time.time()
    run = _Run(
        api_kwargs={"model": agent.model, "max_tokens": 1, "messages": []},
        client=client, model=agent.model, cached_tokens=1000, uncached_tokens=10,
        ttl_s=300.0, deadline_at=now + 300, is_current=lambda: True,
        api_mode="anthropic_messages", witness=context_witness(agent), budget=_Budget(turn=1),
        idle_ok=True, refresh_deadline_at=now + 300,
        billing={"session_id": agent.session_id, "source": "cli", "provider": agent.provider,
                 "base_url": agent.base_url, "model": agent.model,
                 "api_mode": "anthropic_messages", "api_key": "", "reset_epoch": 0},
    )
    warmer._run = run
    warmer._evaluate = lambda _run: SimpleNamespace(
        action="warm", warm_cost=0.01, miss_cost=0.10, expected_savings=0.09, economics_available=True)
    warmer._record = lambda *args, **kwargs: None

    def gated_send(_run):
        entered.set()
        assert release.wait(30)
        return SimpleNamespace(usage=None)

    warmer._send = gated_send
    worker = threading.Thread(target=warmer._refresh, args=(run,), name="prompt-cache-warmer-test")
    worker.start()
    assert entered.wait(30), "the keep-alive send never started"
    return warmer, worker, release


def test_close_retires_instead_of_closing_while_a_warmer_send_is_in_flight(monkeypatch):
    """A keep-alive admitted by the warmer may still hold the shared client on its timer thread.
    close() must only shut pooled sockets down, not hard-close the SDK client under the live send."""
    agent = _bare_agent("test-anthropic-close-in-flight")
    anthropic_client = _FakeAnthropicClient()
    force_closed = MagicMock(return_value=3)
    monkeypatch.setattr(agent, "_force_close_tcp_sockets", force_closed, raising=False)
    monkeypatch.setattr("agent.client_lifecycle.cleanup_vm", lambda _task_id: None)
    monkeypatch.setattr("agent.client_lifecycle.cleanup_browser", lambda _task_id: None)
    warmer, worker, release = _start_blocked_warmer_send(agent, anthropic_client)
    try:
        agent.close()

        force_closed.assert_called_once_with(anthropic_client)
        assert anthropic_client.close_calls == 0
        assert agent._anthropic_client is None
        assert warmer._run is None
    finally:
        release.set()
        worker.join(30)
    assert not worker.is_alive()
    assert anthropic_client.close_calls == 0
