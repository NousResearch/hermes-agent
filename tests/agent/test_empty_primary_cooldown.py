"""Empty primary responses across turns (#146500, reproduction by @mustafaturksavas)."""
from unittest.mock import MagicMock, patch

import pytest

import hermes_time
from agent.fallback_cooldown import primary_still_benched
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_response

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery


@pytest.mark.parametrize("scenario", ["healthy", "removed", "both_empty", "backup_fails_later"])
def test_empty_primary_stays_off_until_expiry_then_recovers(agent, scenario):
    from hermes_cli.fallback_config import apply_fallback_chain_to_agent

    backup_answer = None if scenario == "both_empty" else "backup"
    agent.provider = "openrouter"
    agent.model = "primary-model"
    agent._primary_runtime.update(provider=agent.provider, model=agent.model, base_url=agent.base_url)
    agent._fallback_chain = [{"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}]
    agent._cached_system_prompt = "Answer briefly."
    agent.compression_enabled = False
    primary = agent.client
    primary.chat.completions.create.return_value = _mock_response(content=None, finish_reason="stop")
    backup = MagicMock(api_key="backup", base_url=agent.base_url)
    backup.chat.completions.create.return_value = _mock_response(content=backup_answer, finish_reason="stop")
    with (
        patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.auxiliary_client.resolve_provider_client", return_value=(backup, None)),
        patch("agent.process_bootstrap.OpenAI", return_value=primary),
        patch("agent.retry_utils.jittered_backoff", return_value=0),
        patch.object(hermes_time, "deadline_clock", return_value=1000) as clock,
    ):
        first = agent.run_conversation("first")
        if backup_answer:
            assert first["final_response"] == backup_answer
            assert primary_still_benched(agent)  # gateway must retain this agent
        assert primary.chat.completions.create.call_count >= 2
        primary.chat.completions.create.reset_mock()
        primary.chat.completions.create.return_value = _mock_response(content="recovered", finish_reason="stop")
        if scenario == "removed":
            apply_fallback_chain_to_agent(agent, [])
            clock.return_value = 1001
        elif scenario == "backup_fails_later":
            clock.return_value = 1002
            backup.chat.completions.create.return_value = _mock_response(content=None, finish_reason="stop")
            agent.run_conversation("second")
            primary.chat.completions.create.assert_not_called()
            clock.return_value = 1008
        elif scenario == "healthy":
            clock.return_value = 1059
            assert agent.run_conversation("second")["final_response"] == backup_answer
            primary.chat.completions.create.assert_not_called()
            clock.return_value = 1060
        else:
            # Both routes empty: keep only the existing chain-exhaustion delay.
            clock.return_value = 1006
        assert not primary_still_benched(agent)
        backup.chat.completions.create.reset_mock()
        assert agent.run_conversation("third")["final_response"] == "recovered"
        backup.chat.completions.create.assert_not_called()
        primary.chat.completions.create.assert_called_once()
