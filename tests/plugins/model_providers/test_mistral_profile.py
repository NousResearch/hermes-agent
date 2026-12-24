"""Mistral AI profile: one top-level ``reasoning_effort``, validated per model family.

Mistral answers HTTP 400 for any level a model does not implement, and the accepted set is
NOT the OpenAI ladder: ``mistral-large`` rejects ``none`` and ``low``, ``mistral-medium`` /
``mistral-small`` reject ``medium`` and ``low``, GLM ids reject ``none``/``medium``, Mistral 5
Flash/Nano take ``low``/``high``/``max``, and the non-reasoning families (codestral, ministral,
voxtral, ...) reject the field's presence at all. These tests pin each family's wire decision
without going live.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def mistral_profile():
    """Resolve the registered profile through the real registry, so a plain
    ``ProviderProfile`` replacing it would collapse every assertion below."""
    import model_tools  # triggers provider plugin discovery
    import providers

    profile = providers.get_provider_profile("mistral")
    assert profile is not None, "mistral provider profile must be registered"
    return profile


def test_registered_with_aliases_and_endpoint(mistral_profile):
    import providers

    assert mistral_profile.name == "mistral"
    assert mistral_profile.aliases == ("mistralai", "mistral-ai")
    assert providers.get_provider_profile("mistralai") is mistral_profile
    assert providers.get_provider_profile("mistral-ai") is mistral_profile
    assert mistral_profile.display_name == "Mistral AI"
    assert mistral_profile.auth_type == "api_key"
    assert mistral_profile.base_url == "https://api.mistral.ai/v1"
    assert mistral_profile.env_vars == ("MISTRAL_API_KEY", "MISTRAL_BASE_URL")
    assert mistral_profile.signup_url == "https://console.mistral.ai/"
    assert mistral_profile.default_aux_model == "mistral-small-latest"


def test_live_model_listing_stays_the_base_class_default(mistral_profile):
    """New Mistral models must appear without a code edit, so no allowlist is pinned."""
    assert mistral_profile.models_url == ""
    assert mistral_profile.supports_model_listing is True
    assert mistral_profile.fallback_models == (
        "mistral-large-latest", "mistral-medium-latest", "mistral-small-latest",
        "mistral-5-flash", "mistral-5-nano", "codestral-latest",
        "deepseek-v4-1-flash-1017", "zai-glm-5-3",
    )


def test_default_reasoning_config_is_unset(mistral_profile):
    """Nothing configured → Mistral's own server default applies, recorded as unset."""
    assert mistral_profile.default_reasoning_config(model="mistral-large-latest") is None


@pytest.mark.parametrize(
    "model, effort, expected",
    [
        # mistral-large: medium/high only ("none" and "low" are HTTP 400).
        ("mistral-large-latest", "none", "medium"),
        ("mistral-large-latest", "low", "medium"),
        ("mistral-large-latest", "medium", "medium"),
        ("mistral-large-latest", "high", "high"),
        ("mistral-large-latest", "xhigh", "high"),
        ("mistral-large-latest", "ultra", "high"),
        ("mistral-large-4-2411", "high", "high"),
        # medium / small and their aliases: none/high only.
        ("mistral-medium-latest", "none", "none"),
        ("mistral-medium-latest", "low", "high"),
        ("mistral-medium-latest", "medium", "high"),
        ("mistral-medium-latest", "high", "high"),
        ("mistral-medium-latest", "xhigh", "high"),
        ("mistral-medium-3-5-2601", "medium", "high"),
        ("mistral-small-latest", "none", "none"),
        ("mistral-small-latest", "low", "high"),
        ("mistral-small-latest", "medium", "high"),
        ("mistral-small-latest", "high", "high"),
        ("mistral-small-latest", "xhigh", "high"),
        ("mistral-small-4-2603", "none", "none"),
        ("mistral-vibe-cli-latest", "none", "none"),
        ("mistral-vibe-cli-latest", "medium", "high"),
        ("magistral-medium-latest", "xhigh", "high"),
        # Hosted GLM: low/high/max; the top tier is reached from xhigh and ultra.
        ("zai-glm-5-3", "none", "low"),
        ("zai-glm-5-3", "low", "low"),
        ("zai-glm-5-3", "medium", "low"),
        ("zai-glm-5-3", "high", "high"),
        ("zai-glm-5-3", "xhigh", "max"),
        ("zai-glm-5-3", "ultra", "max"),
        ("glm-5-2", "xhigh", "max"),
        # Mistral 5 Flash / Nano: low/high/max only (no none or medium).
        ("mistral-5-flash", "none", "low"),
        ("mistral-5-flash", "low", "low"),
        ("mistral-5-flash", "medium", "low"),
        ("mistral-5-flash", "high", "high"),
        ("mistral-5-flash", "xhigh", "max"),
        ("mistral-5-flash", "ultra", "max"),
        ("mistral-5-nano", "none", "low"),
        ("mistral-5-nano", "medium", "low"),
        ("mistral-5-nano", "high", "high"),
        ("mistral-5-nano", "xhigh", "max"),
        ("mistral-5-0-flash", "high", "high"),
        ("mistral-5-0-nano", "none", "low"),
        # Hosted DeepSeek: none/low/high.
        ("deepseek-v4-1-flash-1017", "none", "none"),
        ("deepseek-v4-1-flash-1017", "low", "low"),
        ("deepseek-v4-1-flash-1017", "medium", "low"),
        ("deepseek-v4-1-flash-1017", "high", "high"),
        ("deepseek-v4-1-flash-1017", "xhigh", "high"),
    ],
)
def test_family_effort_mapping(mistral_profile, model, effort, expected):
    extra_body, top_level = mistral_profile.build_api_kwargs_extras(
        reasoning_config={"enabled": True, "effort": effort}, model=model,
    )
    assert extra_body == {}
    assert top_level == {"reasoning_effort": expected}


@pytest.mark.parametrize(
    "model, expected",
    [
        ("mistral-large-latest", "medium"),  # no "none" level: its floor is the off switch
        ("mistral-medium-latest", "none"),
        ("mistral-small-latest", "none"),
        ("mistral-vibe-cli-latest", "none"),
        ("mistral-5-flash", "low"),
        ("mistral-5-nano", "low"),
        ("zai-glm-5-3", "low"),
        ("deepseek-v4-1-flash-1017", "none"),
    ],
)
def test_disabled_sends_the_family_floor(mistral_profile, model, expected):
    extra_body, top_level = mistral_profile.build_api_kwargs_extras(
        reasoning_config={"enabled": False}, model=model,
    )
    assert extra_body == {}
    assert top_level == {"reasoning_effort": expected}


@pytest.mark.parametrize(
    "model",
    [
        "ministral-14b-latest",
        "codestral-latest",
        "codestral-embed",
        "voxtral-small-latest",
        "mistral-ocr-latest",
        "mistral-large-2411",  # dated pre-4 id: no effort knob
    ],
)
def test_non_reasoning_families_omit_the_field(mistral_profile, model):
    for reasoning_config in ({"enabled": True, "effort": "high"}, {"enabled": False}, {"effort": "none"}):
        extra_body, top_level = mistral_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config, model=model,
        )
        assert extra_body == {}
        assert top_level == {}, f"{model} must not receive reasoning_effort"


@pytest.mark.parametrize("model", ["mystery-model-latest", "", None])
@pytest.mark.parametrize(
    "effort, expected",
    [("none", "none"), ("low", "high"), ("medium", "high"), ("high", "high"), ("xhigh", "high")],
)
def test_unknown_model_uses_the_medium_small_default(mistral_profile, model, effort, expected):
    _, top_level = mistral_profile.build_api_kwargs_extras(
        reasoning_config={"enabled": True, "effort": effort}, model=model,
    )
    assert top_level == {"reasoning_effort": expected}


@pytest.mark.parametrize(
    "model",
    ["mistralai/mistral-large-latest", "MISTRALAI/MISTRAL-SMALL-LATEST", "mistral/mistral-large-latest",
     "mistralai/mistral-5-flash", "MISTRALAI/MISTRAL-5-0-NANO"],
)
def test_vendor_prefixed_ids_match_their_family(mistral_profile, model):
    _, top_level = mistral_profile.build_api_kwargs_extras(
        reasoning_config={"enabled": True, "effort": "high"}, model=model,
    )
    assert top_level == {"reasoning_effort": "high"}


def test_vendor_prefix_keeps_the_family_floor(mistral_profile):
    """A prefixed large id must not be mistaken for the medium/small ``none`` family."""
    _, top_level = mistral_profile.build_api_kwargs_extras(
        reasoning_config={"enabled": False}, model="mistralai/mistral-large-latest",
    )
    assert top_level == {"reasoning_effort": "medium"}


@pytest.mark.parametrize(
    "reasoning_config",
    [None, {}, {"enabled": True}, {"enabled": True, "effort": ""}, {"enabled": True, "effort": "   "}],
)
def test_nothing_requested_omits_the_field(mistral_profile, reasoning_config):
    for model in ("mistral-large-latest", "mistral-small-latest", "mistral-5-flash", "zai-glm-5-3", "codestral-latest"):
        extra_body, top_level = mistral_profile.build_api_kwargs_extras(
            reasoning_config=reasoning_config, model=model,
        )
        assert extra_body == {}
        assert top_level == {}


@pytest.mark.parametrize("reasoning_config", ["high", ["high"], 42])
def test_non_dict_reasoning_config_omits_the_field(mistral_profile, reasoning_config):
    extra_body, top_level = mistral_profile.build_api_kwargs_extras(
        reasoning_config=reasoning_config, model="mistral-large-latest",
    )
    assert extra_body == {}
    assert top_level == {}
