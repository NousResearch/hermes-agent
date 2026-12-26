"""Unit tests for the Upstage Solar provider profile.

Upstage Solar is a plain OpenAI-compatible api-key provider, so this verifies
the profile is registered correctly and wires the expected identity, endpoint,
auth, and catalog fields — the contract every downstream layer (auth, models,
doctor, runtime_provider, transport) reads from.
"""

from __future__ import annotations

import pytest

@pytest.fixture
def upstage_profile():
    """Resolve the registered Upstage profile via the provider registry.

    Importing ``model_tools`` triggers plugin discovery, which registers the
    Upstage profile. Going through ``get_provider_profile`` keeps the test
    honest about the actual registration path (name + alias resolution).
    """
    import tools.schemas
    import providers

    profile = providers.get_provider_profile("upstage")
    assert profile is not None, "upstage provider profile must be registered"
    return profile

class TestUpstageProfile:

    def test_fallback_models_are_agentic_pro_only(self, upstage_profile):
        # Only the agentic, tool-calling Solar Pro models belong in the offline
        # catalog — Mini is capable but not agentic, so it's never promoted as a
        # default. Live /v1/models still surfaces everything when a key is set.
        # Behavior contract (not a frozen list): non-empty, no denied families.
        assert upstage_profile.fallback_models
        for denied in ("solar-mini", "syn-pro"):
            assert not any(
                denied in m for m in upstage_profile.fallback_models
            ), f"non-agentic family {denied!r} must not be a fallback default"

class TestUpstageReasoning:
    """``build_api_kwargs_extras`` wires Solar's top-level ``reasoning_effort``.

    Solar Pro accepts ``reasoning_effort`` (minimal|low|medium|high, default
    minimal=off) and never requires echoing ``reasoning_content`` back, so only
    the request field is emitted — always top-level, never in extra_body.
    """

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_pro_explicit_effort_passes_through(self, upstage_profile, effort):
        extra_body, top_level = upstage_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}, model="solar-pro3"
        )
        assert extra_body == {}
        assert top_level == {"reasoning_effort": effort}

    def test_unknown_future_effort_collapses_to_high(self, upstage_profile):
        # Guard against the #62650 recurrence: a future effort level Hermes
        # adds above "high" must collapse to Solar's strongest, not silently
        # downgrade to the medium default.
        _, top_level = upstage_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "hyperthink"},
            model="solar-pro3",
        )
        assert top_level == {"reasoning_effort": "high"}

    def test_disabled_omits_field(self, upstage_profile):
        # `/reasoning none` → enabled False → explicitly off.
        _, top_level = upstage_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False, "effort": "high"}, model="solar-pro3"
        )
        assert top_level == {}

    @pytest.mark.parametrize(
        "model", ["solar-pro3", "solar-pro", "solar-open2", "solar-mini4", "solar-mini4-preview"]
    )
    def test_no_config_defaults_reasoning_on(self, upstage_profile, model):
        # Unset reasoning_config → default ON at medium (matches the /reasoning
        # "medium (default)" label), not Solar's server default of minimal/off.
        _, top_level = upstage_profile.build_api_kwargs_extras(model=model)
        assert top_level == {"reasoning_effort": "medium"}

    @pytest.mark.parametrize(
        "model", ["solar-mini", "solar-mini-250422", "solar-mini-202610", "solar-mini@q4", "syn-pro"]
    )
    def test_deny_listed_models_never_send_reasoning(self, upstage_profile, model):
        # solar-mini / syn-pro ignore reasoning_effort, so never send it —
        # even when the user explicitly enables reasoning. Later mini
        # generations (solar-mini4) do reason and are not deny-listed.
        extra_body, top_level = upstage_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        )
        assert extra_body == {}
        assert top_level == {}

    @pytest.mark.parametrize(
        "model",
        ["solar-mini-4-5", "solar-mini-4-5-261203", "solar-mini-4", "upstage/solar-mini-4-5"],
    )
    def test_hyphenated_mini_generations_send_reasoning(self, upstage_profile, model):
        # Upstage writes the generation with a hyphen since Solar Mini 4.5. A one- or two-digit
        # generation is not a legacy dated id (solar-mini-250422), so the setting must be sent.
        _, unset = upstage_profile.build_api_kwargs_extras(model=model)
        assert unset == {"reasoning_effort": "medium"}
        _, high = upstage_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"}, model=model
        )
        assert high == {"reasoning_effort": "high"}

    def test_none_model_defaults_to_reasoning(self, upstage_profile):
        # No model in context → treated as reasoning-capable, consistent with
        # the provider default (fallback_models[0] == "solar-pro3").
        _, top_level = upstage_profile.build_api_kwargs_extras(model=None)
        assert top_level == {"reasoning_effort": "medium"}
