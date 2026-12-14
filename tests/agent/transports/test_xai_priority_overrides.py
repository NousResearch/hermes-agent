"""xAI Priority Processing is opt-in for the model sent to Responses."""

import pytest

from agent.transports.codex import ResponsesApiTransport


@pytest.mark.parametrize(("model", "target", "tier", "expected"), [
    ("grok-4.6", "grok-4.3", "priority", None),
    ("grok-4.6", "grok-4.70", "priority", None),
    ("grok-4.3", "grok-4.7", "priority", "priority"),
    ("grok-4.3", "grok-4.7", None, None),
])
def test_xai_priority_follows_overridden_model(model, target, tier, expected):
    overrides = {"model": target}
    if tier is not None:
        overrides["service_tier"] = tier
    transport = ResponsesApiTransport()
    request = transport.build_kwargs(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        provider="xai",
        base_url="https://api.x.ai/v1",
        is_xai_responses=True,
        request_overrides=overrides,
    )
    wire = transport.preflight_kwargs(request, sanitize_harmony_tokens=True)
    assert wire["model"] == target
    if expected is None:
        assert "service_tier" not in wire
    else:
        assert wire["service_tier"] == expected


@pytest.mark.parametrize("start", ["grok-4.7", "grok-4.6"])
def test_non_reasoning_override_rejects_both_grok_fields(start):
    target = "grok-4.20-0309-non-reasoning"
    request = ResponsesApiTransport().build_kwargs(
        model=start, messages=[{"role": "user", "content": "hi"}], tools=[],
        provider="xai", is_xai_responses=True, base_url="https://api.x.ai/v1",
        reasoning_config={"effort": "high"},
        request_overrides={"model": target, "service_tier": "priority"},
    )
    assert request["model"] == target
    assert "service_tier" not in request
    assert "reasoning" not in request
