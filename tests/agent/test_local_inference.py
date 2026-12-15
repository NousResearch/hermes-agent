"""privacy.local_inference_only: no model route that leaves this machine is bound or launched."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from run_agent import AIAgent


def _locked_agent(fallback_model):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="no-key-required", base_url="http://127.0.0.1:18431/v1", provider="custom",
            model="local-model", quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=fallback_model,
        )
    agent.client = MagicMock()
    agent._local_inference_locked = True  # the session started with privacy.local_inference_only on
    return agent


def _client(base_url):
    return SimpleNamespace(base_url=base_url, api_key="k")


def test_locked_session_never_binds_a_remote_fallback():
    """A remote fallback entry is skipped, a local one is still used; with only remote entries the
    swap fails and the agent stays on its local model (the turn surfaces the connection error)."""
    agent = _locked_agent([
        {"provider": "openrouter", "model": "openai/gpt-4o-mini"},
        {"provider": "custom", "model": "backup-local", "base_url": "http://192.168.1.20:8080/v1"},
    ])
    clients = {"openrouter": _client("https://openrouter.ai/api/v1"), "custom": _client("http://192.168.1.20:8080/v1")}
    with patch("agent.auxiliary_client.resolve_provider_client",
               side_effect=lambda provider, model, **kw: (clients[provider], model)):
        assert agent._try_activate_fallback() is True
    assert (agent.provider, agent.model) == ("custom", "backup-local")

    remote_only = _locked_agent([{"provider": "openrouter", "model": "openai/gpt-4o-mini"}])
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(clients["openrouter"], "openai/gpt-4o-mini")):
        assert remote_only._try_activate_fallback() is False
    assert (remote_only.model, remote_only.base_url) == ("local-model", "http://127.0.0.1:18431/v1")


def test_locked_parent_refuses_a_child_with_any_remote_leg():
    from agent.local_inference import child_route_refusal

    parent = SimpleNamespace(_local_inference_locked=True)
    local = {"provider": "custom", "model": "m", "base_url": "http://localhost:11434/v1"}
    assert child_route_refusal({**local, "fallback_model": []}, parent) is None
    remote_fb = {**local, "fallback_model": [{"provider": "custom", "model": "gpt", "base_url": "https://api.example.com/v1"}]}
    assert "api.example.com" in (child_route_refusal(remote_fb, parent) or "")
    assert child_route_refusal({**local, "base_url": "https://api.example.com/v1"}, parent)
    assert child_route_refusal(remote_fb, SimpleNamespace()) is None  # lock off: unchanged behaviour
