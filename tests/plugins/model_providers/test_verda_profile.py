"""Verda model discovery, capabilities, and Chat Completions reasoning controls."""

import pytest


KIMI = "kimi-k3-1-pro"
DEEPSEEK = "deepseek-4-1-flash-1017"


@pytest.fixture
def verda_profile():
    import model_tools  # noqa: F401 - triggers provider discovery
    import providers

    profile = providers.get_provider_profile("verda")
    assert profile is not None, "Verda provider must be discovered"
    return profile


def test_fallback_models_and_auxiliary_default(verda_profile):
    assert KIMI in verda_profile.fallback_models
    assert DEEPSEEK in verda_profile.fallback_models
    assert verda_profile.default_aux_model == KIMI


@pytest.mark.parametrize("model", [KIMI, DEEPSEEK])
def test_model_capabilities(verda_profile, model):
    capabilities = verda_profile.model_capabilities[model]
    assert capabilities["supports_reasoning"] is True
    assert capabilities["supports_vision"] is True
    assert capabilities["supports_tools"] is True
    assert capabilities["context_window"] == 1_048_576
    assert verda_profile.supported_reasoning_efforts(model) == (
        "none",
        "low",
        "high",
        "max",
    )


@pytest.mark.parametrize("model", [KIMI, DEEPSEEK])
@pytest.mark.parametrize(
    "config, expected",
    [
        ({"effort": "low"}, "low"),
        ({"effort": "high"}, "high"),
        ({"effort": "max"}, "max"),
        ({"effort": "minimal"}, "low"),
        ({"effort": "medium"}, "low"),
        ({"effort": "xhigh"}, "high"),
        ({"effort": "ultra"}, "max"),
        (None, None),
        ({}, None),
        ({"enabled": True}, None),
        ({"effort": "none"}, "none"),
        ({"enabled": False}, "none"),
        ({"enabled": False, "effort": "high"}, "none"),
        ({"effort": "future-tier"}, None),
    ],
)
def test_reasoning_effort_reaches_request(verda_profile, model, config, expected):
    from agent.transports.chat_completions import ChatCompletionsTransport

    kwargs = ChatCompletionsTransport().build_kwargs(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        tools=None,
        provider_profile=verda_profile,
        provider_name="verda",
        reasoning_config=config,
        supports_reasoning=False,
    )

    if expected is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == expected

    extra_body = kwargs.get("extra_body") or {}
    assert "reasoning" not in extra_body
    assert "thinking" not in extra_body
    assert "reasoning_effort" not in extra_body


def test_unknown_model_does_not_inherit_verda_reasoning(verda_profile):
    assert verda_profile.supported_reasoning_efforts("unknown-model") is None

    extra_body, top_level = verda_profile.build_api_kwargs_extras(
        model="unknown-model",
        reasoning_config={"enabled": True, "effort": "high"},
    )

    assert extra_body == {}
    assert top_level == {}