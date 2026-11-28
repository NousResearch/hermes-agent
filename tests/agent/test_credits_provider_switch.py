"""Credit notices belong to the route that produced them, not the agent's lifetime."""

from unittest.mock import Mock

import pytest

from agent.credits_tracker import CreditsState, new_credits_latch
from run_agent import AIAgent


@pytest.fixture
def agent(monkeypatch):
    a = AIAgent.__new__(AIAgent)
    a.provider = a.requested_provider = "nous"
    a.model = "paid-model"
    a.base_url = "https://inference-api.nousresearch.com/v1"
    a.api_key = "test-key"
    a.api_mode = "chat_completions"
    a.client = Mock()
    a._client_kwargs = {}
    a.context_compressor = None
    a._primary_runtime = {}
    a._fallback_chain = []
    a._credits_state = CreditsState(paid_access=False, captured_at=1)
    a._credits_session_start_micros = 0
    a._credits_latch = new_credits_latch()
    a._credits_notices_enabled_cache = True
    a.notice_callback = Mock()
    a.notice_clear_callback = Mock()
    monkeypatch.setattr(a, "_create_openai_client", Mock(return_value=Mock()))
    monkeypatch.setattr("hermes_cli.models_pricing.peek_cached_pricing", lambda *_: {"paid-model": {}})
    monkeypatch.setattr("agent.credits_tracker.is_free_tier_model", lambda *_: False)
    return a


def switch_to(a, provider="openai-codex"):
    a.switch_model(
        new_model="paid-model", new_provider=provider, api_key="test-key",
        base_url=("https://inference-api.nousresearch.com/v1" if provider == "nous"
                  else "https://chatgpt.com/backend-api/codex"),
        api_mode="chat_completions",
    )


def test_successful_switch_clears_only_this_agents_credit_notices(agent):
    agent._emit_credits_notices()
    assert agent.notice_callback.call_args.args[0].key == "credits.depleted"
    switch_to(agent)
    assert agent._credits_state is None
    assert agent._credits_session_start_micros is None
    assert not agent._credits_latch["active"]
    agent.notice_clear_callback.assert_called_once_with("credits.depleted")
    agent.notice_callback.reset_mock()
    agent._emit_credits_notices()
    agent.notice_callback.assert_not_called()


def test_failed_switch_keeps_valid_warning(agent):
    agent._emit_credits_notices()
    state = agent._credits_state
    agent._create_openai_client.side_effect = RuntimeError("client build failed")
    with pytest.raises(RuntimeError, match="client build failed"):
        switch_to(agent)
    assert agent.provider == "nous"
    assert agent._credits_state is state
    assert "credits.depleted" in agent._credits_latch["active"]
    agent.notice_clear_callback.assert_not_called()
