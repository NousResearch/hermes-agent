"""``_AnthropicCompletionsAdapter`` keeps the Messages API's own usage fields.

The adapter returns an OpenAI-shaped response. It used to rebuild ``usage`` as just
``{prompt_tokens, completion_tokens, total_tokens}``, while ``normalize_usage`` reads the Anthropic
shape (``input_tokens``, ``output_tokens``, ``cache_*_input_tokens``) for ``provider="anthropic"``.
Every auxiliary call on a direct Anthropic route (titles, compression, approvals, MoA advisors)
then normalized to zero tokens: ``record_aux_usage`` skipped it and MoA priced it at $0.
"""
import types

import pytest

from agent import auxiliary_client as aux
from agent.usage_pricing import normalize_usage


def _native_usage(**overrides):
    fields = dict(input_tokens=35, output_tokens=4, cache_read_input_tokens=1200, cache_creation_input_tokens=300,
                  cache_creation=types.SimpleNamespace(ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=300))
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


def _create(monkeypatch, usage):
    monkeypatch.setattr("agent.anthropic_adapter.create_anthropic_message",
                        lambda client, api_kwargs, **_: types.SimpleNamespace(content=[], usage=usage))
    monkeypatch.setattr("agent.transports.get_transport", lambda name: types.SimpleNamespace(
        normalize_response=lambda r, **_: types.SimpleNamespace(content="OK", tool_calls=None, reasoning=None,
                                                               finish_reason="stop")))
    adapter = aux._AnthropicCompletionsAdapter(object(), "claude-x", base_url="http://h")
    return adapter.create(model="claude-x", messages=[{"role": "user", "content": "hi"}], max_tokens=8)


def test_anthropic_usage_normalizes_to_real_token_buckets(monkeypatch):
    response = _create(monkeypatch, _native_usage())

    usage = normalize_usage(response.usage, provider="anthropic", api_mode="anthropic_messages")

    assert (usage.input_tokens, usage.output_tokens) == (35, 4)
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (1200, 300)
    assert usage.cache_write_by_ttl == (("1h", 300),)


def test_openai_shaped_aliases_stay_for_chat_shaped_readers(monkeypatch):
    usage = _create(monkeypatch, _native_usage()).usage

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (35, 4, 39)


@pytest.mark.parametrize("usage", [None, _native_usage(input_tokens=None, output_tokens=None,
                                                       cache_read_input_tokens=None, cache_creation_input_tokens=None,
                                                       cache_creation=None)])
def test_missing_usage_fields_degrade_to_zero_not_errors(monkeypatch, usage):
    response = _create(monkeypatch, usage)

    normalized = normalize_usage(response.usage, provider="anthropic")
    assert (normalized.input_tokens, normalized.output_tokens) == (0, 0)
