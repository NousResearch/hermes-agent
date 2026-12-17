"""DeepSeek V4.1 bare-enum 400 through recovery and the real custom transport (#143247).

Uses the existing wire-agent boundary; provider discovery, request construction,
classifier and recovery functions are original imports. No HTTP/model call runs.
"""
import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.route_verdicts import reset_route_verdicts
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile
from tests.agent.test_reasoning_disable_recovery import (
    _FakeApiError,
    _WireAgent,
    _recover,
    _wire_reasoning_config,
)

_MESSAGE = (
    "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
    "or an integer within [1, 100] in chat_template_kwargs"
)


def _wire(agent):
    profile = get_provider_profile("custom")
    assert profile is not None
    return ChatCompletionsTransport().build_kwargs(
        agent.model,
        [{"role": "user", "content": "hi"}],
        tools=None,
        provider_profile=profile,
        reasoning_config=_wire_reasoning_config(agent),
        base_url=agent.base_url,
    )


@pytest.mark.parametrize("effort", ["medium", "minimal"])
def test_bare_enum_retry_omits_effort_in_actual_transport_until_route_reset(effort):
    agent = _WireAgent({"enabled": True, "effort": effort})
    agent.model = "dsk-41-flash-1017"
    first = _wire(agent)
    assert first["reasoning_effort"] == effort
    error = _FakeApiError(400, _MESSAGE)
    error.body["error"].update(type="BadRequestError", param=None, code=400)
    classified = classify_api_error(error, provider=agent.provider, model=agent.model)
    assert classified.reason == FailoverReason.reasoning_mandatory
    assert classified.retryable and not classified.should_fallback

    _recover(agent, _MESSAGE)
    for _ in range(2):
        request = _wire(agent)
        assert "reasoning_effort" not in request
        extras = request.get("extra_body") or {}
        assert "reasoning_effort" not in extras and "reasoning" not in extras
        assert not agent.activated, "reasoning-argument mismatch must not activate fallback"
    assert agent.reasoning_config == {"enabled": True, "effort": effort}
    assert any("rejects reasoning effort" in notice for notice in agent.notices)

    # A new route must not inherit the previous endpoint's rejected-effort state.
    reset_route_verdicts(agent)
    assert _wire(agent)["reasoning_effort"] == effort
