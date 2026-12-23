"""A session pinned to its fallback returns to a plugin provider whose plan window reopened early."""

import time
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
import pytest
import hermes_time
from run_agent import AIAgent
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from providers.base import ProviderProfile
NAME = 'plan-provider-plugin'

class Profile(ProviderProfile):
    answer, asked = None, 0
    def fetch_account_usage(self, *, base_url=None, api_key=None):
        type(self).asked += 1
        if isinstance(self.answer, Exception): raise self.answer
        return AccountUsageSnapshot(provider=NAME, source='test', fetched_at=datetime.now(UTC),
                                    unavailable_reason=getattr(self, 'unavailable', None),
                                    windows=tuple(AccountUsageWindow(label=l, used_percent=p, scope=s) for l, p, s in self.answer or ()))

@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    tools = [{'type': 'function', 'function': {'name': 'web_search', 'description': 'x', 'parameters': {'type': 'object', 'properties': {}}}}]
    with patch('tools.schemas.get_tool_definitions', return_value=tools), patch('tools.schemas.check_toolset_requirements', return_value={}), \
            patch('agent.process_bootstrap.OpenAI'):
        a = AIAgent(api_key='test-key-12345678', base_url='https://my-llm.example.com/v1', provider='custom', quiet_mode=True,
                    skip_context_files=True, skip_memory=True, fallback_model={'provider': 'openrouter', 'model': 'anthropic/claude-sonnet-4'})
    a.client = MagicMock()
    a._primary_runtime = {**a._primary_runtime, 'provider': NAME, 'base_url': 'process://' + NAME, 'model': 'plan-model'}
    pin(a); Profile.asked, Profile.answer = 0, None
    import providers
    real = providers.get_provider_profile
    monkeypatch.setattr(providers, 'get_provider_profile', lambda n, *x, **k: Profile(name=NAME) if n == NAME else real(n, *x, **k))
    return a

def pin(a):
    a._fallback_index = 0
    client = MagicMock(api_key='fallback-key-1234', base_url='https://openrouter.ai/api/v1')
    with patch('agent.auxiliary_client.resolve_provider_client', return_value=(client, None)):
        assert a._try_activate_fallback() is True
    a._rate_limited_until = hermes_time.deadline_clock() + 3 * 86400

def restore(a, answer):
    Profile.answer = answer
    with patch('agent.route_binding.reinstall_primary_runtime') as put_back:
        a._restore_primary_runtime()
    return put_back.called

OPEN, SPENT = [('Weekly', 0.0, 'account')], [('Weekly', 100.0, 'account')]

def test_returns_after_an_early_reset(agent):
    assert restore(agent, OPEN) is True

def test_stays_while_the_week_is_spent(agent):
    assert restore(agent, SPENT) is False

@pytest.mark.parametrize('answer', [None, [('Weekly', None, 'account')], [('Weekly', -5.0, 'account')], RuntimeError('no answer'), [('Fable', 0.0, 'model')]])
def test_any_doubt_stays_on_the_fallback(agent, answer):
    assert restore(agent, answer) is False

def test_a_spent_model_window_keeps_the_fallback(agent):
    """It may be the primary's own model, which would refuse again at once."""
    assert restore(agent, OPEN + [('Model week', 100.0, 'model')]) is False


def test_an_open_model_window_does_not_matter(agent):
    assert restore(agent, OPEN + [('Model week', 40.0, 'model')]) is True


def test_a_short_rate_limit_just_runs_out(agent):
    agent._rate_limited_until = hermes_time.deadline_clock() + 60
    assert restore(agent, OPEN) is False
    assert Profile.asked == 0


def test_a_reading_marked_unavailable_keeps_the_fallback(agent, monkeypatch):
    monkeypatch.setattr(Profile, 'unavailable', 'signed out', raising=False)
    assert restore(agent, OPEN) is False


def test_a_pooled_login_is_left_to_its_pool(agent):
    pool = MagicMock(provider=NAME)
    pool.has_credentials.return_value = True
    with patch('agent.custom_entry_pool.load_runtime_pool', return_value=pool):
        assert restore(agent, OPEN) is False
    pool.has_credentials.assert_called_once()
    assert Profile.asked == 0


def test_asks_again_after_the_interval(agent):
    assert restore(agent, SPENT) is False
    agent._plugin_reopen_checked_at -= 301
    assert restore(agent, OPEN) is True
    assert Profile.asked == 2


def test_asks_at_most_once_per_interval(agent):
    for _ in range(5): assert restore(agent, SPENT) is False
    assert Profile.asked == 1

def test_a_wrong_answer_does_not_flip_back_every_turn(agent):
    assert restore(agent, OPEN) is True
    agent._fallback_activated, agent._rate_limited_until = True, hermes_time.deadline_clock() + 3 * 86400  # Claude refused again
    assert restore(agent, OPEN) is False
