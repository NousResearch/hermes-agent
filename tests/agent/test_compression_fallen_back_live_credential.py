"""The latched compression fallback must summarize with the key the main agent sends now (#138469).

After the aux summary model fails, the summary call is pinned to the main route. The compressor
carries its own copy of that route's key, and pool rotation moved only the agent's copy: Anthropic
revokes the rotated OAuth token, so every later compaction 401'd while the main loop kept working.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import anthropic_adapter
from agent.context_compressor import ContextCompressor
from agent.conversation_compression import _refresh_main_credential
from run_agent import AIAgent

# Shape prefixes only, assembled at runtime: never a real credential.
OLD = "sk-ant-" + "oat01-rotated-away-test-only"
NEW = "sk-ant-" + "oat01-live-after-rotation-test-only"
BASE = "https://api.anthropic.com"


def _latched_compressor(base_url):
    with patch("agent.context_compressor.get_model_context_length", return_value=200000):
        compressor = ContextCompressor(
            model="claude-opus-5-5", provider="anthropic", base_url=base_url, api_key=OLD,
            api_mode="anthropic_messages", quiet_mode=True, summary_model_override="aux-model",
        )
    compressor._fallback_to_main_for_compression(Exception("Error code: 403 quota"), "failed", failed_model="aux-model")
    return compressor


def _rotated_agent(compressor):
    """A native Anthropic agent that rotated OLD -> NEW through the real pool swap."""
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.api_mode = "anthropic", "claude-opus-5-5", "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = BASE
    agent.api_key = agent._anthropic_api_key = OLD
    agent._is_anthropic_oauth, agent._oauth_1m_beta_disabled = True, False
    agent._credential_pool, agent._credential_pool_entry_id = None, "first"
    agent._anthropic_client = anthropic_adapter.build_anthropic_client(OLD, BASE)
    agent.context_compressor = compressor
    agent._try_refresh_anthropic_client_credentials = lambda: False  # nothing refreshed in place
    entry = SimpleNamespace(id="second", runtime_api_key=NEW, access_token=NEW, runtime_base_url=BASE, base_url=BASE)
    assert agent._swap_credential(entry) is True
    return agent


def _summary_call_keys(compressor):
    seen = {}

    def fake_call_llm(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nsummary " + "x " * 40), finish_reason="stop")])

    with patch("agent.context_compressor.call_llm", side_effect=fake_call_llm):
        compressor._call_summary_llm([{"role": "user", "content": "summarize"}], 0.0)
    return seen.get("api_key"), seen["main_runtime"]["api_key"]


@pytest.mark.parametrize("compressor_base, expected", [
    (BASE, (NEW, NEW)),                                 # same route: the live key goes out
    ("https://gateway.example/anthropic", (OLD, OLD)),  # a compressor on another endpoint keeps its own key
])
def test_latched_summary_after_pool_rotation_sends_the_live_key(compressor_base, expected):
    compressor = _latched_compressor(compressor_base)
    agent = _rotated_agent(compressor)

    _refresh_main_credential(agent)  # the pre-compression step of every compaction

    assert _summary_call_keys(compressor) == expected
    agent._anthropic_client.close()


def test_access_error_on_the_pinned_main_route_releases_the_latch():
    """A dead main route must not stay pinned: the next attempt re-reads auxiliary.compression."""
    compressor = _latched_compressor(BASE)
    revoked = Exception("Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', "
                        "'message': 'OAuth access token has been revoked.'}}")
    revoked.status_code = 401

    with patch("agent.context_compressor.call_llm", side_effect=revoked):
        summary = compressor._generate_summary([
            {"role": "user", "content": "do something"}, {"role": "assistant", "content": "ok"},
        ])

    assert summary is None
    assert compressor._summary_model_fallen_back is False
    assert compressor._last_summary_auth_failure is True
