"""Bedrock Converse takes part in the truncation-retry output ladder like every other wire: an omitted
cap is Bedrock's 4096 default for Claude (not the model maximum), so Claude gets its ceiling; the
one-shot boosted cap reaches ``inferenceConfig.maxTokens``; and the ladder never exceeds the ceiling.
Regression for #37298."""
from types import SimpleNamespace

from agent import bedrock_adapter
from agent.chat_completion_helpers import _build_bedrock_kwargs
from agent.transports import get_transport
from agent.turn_truncation import _model_output_limit, boosted_output_cap
from run_agent import AIAgent

_MSGS = [{"role": "user", "content": "hi"}]
_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"


def _bedrock_agent(model="global.anthropic.claude-sonnet-5-5", max_tokens=None, ephemeral=None):
    import agent.transports.bedrock
    transport = get_transport("bedrock_converse")
    return SimpleNamespace(
        model=model, api_mode="bedrock_converse", max_tokens=max_tokens,
        _ephemeral_max_output_tokens=ephemeral, _get_transport=lambda: transport,
    )


def _sent_cap(agent):
    kwargs = _build_bedrock_kwargs(agent, _MSGS, None, None)
    return AIAgent._requested_output_cap_from_api_kwargs(kwargs)


def test_converse_sends_claude_ceiling_and_consumes_the_boost(monkeypatch):
    agent = _bedrock_agent(ephemeral=16_384)
    assert _sent_cap(agent) == 16_384
    assert agent._ephemeral_max_output_tokens is None  # consumed exactly once
    assert _sent_cap(agent) == 128_000  # no configured cap: the model ceiling, not Bedrock's 4096
    assert _sent_cap(_bedrock_agent(max_tokens=32_768)) == 32_768  # a configured cap still wins
    assert _sent_cap(_bedrock_agent(model="amazon.nova-pro-v1:0")) is None  # other vendors: provider default
    # An application profile wrapping Claude names no model; it resolves like every other capability gate.
    monkeypatch.setitem(bedrock_adapter._inference_profile_model_cache, _PROFILE_ARN,
                        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-5-5")
    assert _sent_cap(_bedrock_agent(model=_PROFILE_ARN)) == 128_000


def test_ladder_knows_the_claude_ceiling_on_converse():
    assert _model_output_limit(_bedrock_agent()) == 128_000
    assert _model_output_limit(_bedrock_agent(model="amazon.nova-pro-v1:0")) is None
    # Already at the ceiling: a retry must not ask Bedrock for more than the model allows.
    assert boosted_output_cap(_bedrock_agent(), 128_000, 1) == 128_000


def test_ladder_stops_at_a_card_stated_ceiling():
    agent = _bedrock_agent(model="global.amazon.ergo-1.0")
    sent = _sent_cap(agent)
    assert boosted_output_cap(agent, sent, 1) == sent
