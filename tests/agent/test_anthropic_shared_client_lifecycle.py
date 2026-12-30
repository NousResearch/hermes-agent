"""Shared native Anthropic SDK client teardown on ``release_clients()`` / ``close()``.

The native Anthropic client is kept on ``agent._anthropic_client`` (unlike the OpenAI-wire
client on ``agent.client``). Neither cache eviction (``release_clients()``) nor hard agent
teardown (``close()``) owned it, so its httpx pool leaked until interpreter exit.
"""

import threading
from unittest.mock import MagicMock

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
    monkeypatch.setattr("run_agent.cleanup_vm", lambda _task_id: None)
    monkeypatch.setattr("run_agent.cleanup_browser", lambda _task_id: None)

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
    monkeypatch.setattr("run_agent.cleanup_vm", lambda _task_id: None)
    monkeypatch.setattr("run_agent.cleanup_browser", lambda _task_id: None)

    agent.close()

    assert anthropic_client.close_calls == 1
    assert agent._anthropic_client is None
