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
