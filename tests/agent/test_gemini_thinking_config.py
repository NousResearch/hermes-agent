"""Disabling reasoning must actually stop (or minimise) Gemini thinking (#91927).

``includeThoughts: False`` only hides thought parts; the model still reasons
internally and bills thought tokens against maxOutputTokens, starving small
budgets (title generation's 64 tokens). Gemini 2.5 documents ``thinkingBudget: 0``
as the real off switch; Gemini 3+ deprecated that field in favour of the
``thinkingLevel`` string enum (which has no "none"), so the disable path uses its
lowest universally supported level ("low").
"""

import pytest

from agent.transports.chat_completions import (
    _build_gemini_thinking_config,
    _snake_case_gemini_thinking_config,
)


@pytest.mark.parametrize(
    "model,disabled_field",
    [
        ("gemini-2.5-flash", ("thinkingBudget", 0)),      # 2.5 still documents thinkingBudget
        ("gemini-3.6-flash", ("thinkingLevel", "low")),   # 3+ deprecated thinkingBudget → thinkingLevel
        ("gemini-3.1-pro", ("thinkingLevel", "low")),
        ("gemini-4-argon", ("thinkingLevel", "low")),     # a new generation is not treated as legacy
        ("google/gemini-4-argon", ("thinkingLevel", "low")),
        ("gemini-flash-lite-latest", ("thinkingLevel", "low")),  # every -latest alias, not just flash
        ("gemini-flash-latest", ("thinkingLevel", "low")),
        ("gemini-1.5-flash", None),                        # pre-2.5: thinking control undocumented
    ],
)
def test_disabled_reasoning_bounds_thinking_where_supported(model, disabled_field):
    for reasoning in ({"enabled": False}, {"effort": "none"}):
        config = _build_gemini_thinking_config(model, reasoning)
        assert config is not None
        assert config.get("includeThoughts") is False
        if disabled_field is None:
            assert "thinkingBudget" not in config
            assert "thinkingLevel" not in config
        else:
            field, value = disabled_field
            assert config.get(field) == value
            other = "thinkingLevel" if field == "thinkingBudget" else "thinkingBudget"
            assert other not in config


def test_enabled_reasoning_bounds_thinking_budget_and_non_gemini_gets_nothing():
    # Enabled reasoning must not be silently strangled by a zero budget / low level.
    for reasoning in ({"enabled": True}, {"effort": "medium"}):
        config = _build_gemini_thinking_config("gemini-2.5-flash", reasoning)
        assert config is not None
        assert config.get("includeThoughts") is True
        assert config["thinkingBudget"] == 2048
        assert "thinkingLevel" not in config
    # Non-Gemini models on the same provider 400 on the field entirely (#17426).
    assert _build_gemini_thinking_config("gpt-4o", {"enabled": False}) is None
    assert _build_gemini_thinking_config("gemma-2b", {"enabled": False}) is None


def test_snake_case_translation_carries_thinking_controls():
    translated = _snake_case_gemini_thinking_config({"includeThoughts": False, "thinkingBudget": 0})
    assert translated == {"include_thoughts": False, "thinking_budget": 0}
    translated = _snake_case_gemini_thinking_config({"includeThoughts": False, "thinkingLevel": "low"})
    assert translated == {"include_thoughts": False, "thinking_level": "low"}
    translated = _snake_case_gemini_thinking_config({"includeThoughts": False})
    assert translated == {"include_thoughts": False}


@pytest.mark.parametrize(
    "reasoning,level,shown,budget",
    [
        ({"effort": "none"}, "low", False, None),  # Gemini 4 cannot stop thinking: floor level, hidden
        ({"effort": "minimal"}, "low", True, None),  # "minimal" 400s on Gemini 4
        ({"effort": "medium"}, "medium", True, None),
        ({"effort": "high"}, "high", True, None),
        ({"effort": "xhigh"}, "high", True, 262_144),  # above high buys long-decode budget instead
        ({"effort": "max"}, "high", True, 1_048_576),
    ],
)
def test_gemini4_maps_effort_to_thinking_level_and_long_decode_budget(reasoning, level, shown, budget):
    from providers import get_provider_profile

    config = _build_gemini_thinking_config("gemini-4-argon", reasoning)
    assert config == {"includeThoughts": shown, "thinkingLevel": level}  # never thinkingBudget (400 with a level)
    profile = get_provider_profile("gemini")
    if profile is None:
        pytest.skip("google model-provider plugin not installed")
    native = profile.build_extra_body(model="gemini-4-argon", reasoning_config=reasoning,
                                      base_url="https://generativelanguage.googleapis.com/v1beta")
    assert native.get("max_output_tokens") == budget
    # The OpenAI-compat subpath has no long decode: no budget rides there.
    compat = profile.build_extra_body(model="gemini-4-argon", reasoning_config=reasoning,
                                      base_url="https://generativelanguage.googleapis.com/v1beta/openai")
    assert "max_output_tokens" not in compat


@pytest.mark.parametrize(
    "model,effort,level,budget",
    [
        ("gemini-4-hydrogen", "medium", "medium", None),
        ("gemini-4-hydrogen", "high", "high", None),
        ("gemini-4-hydrogen", "xhigh", "xhigh", 262_144),
        ("google/gemini-4-hydrogen", "max", "xhigh", 1_048_576),
        ("gemini-4-neon", "medium", "medium", None),
        ("gemini-4-neon", "high", "high", None),
        ("gemini-4-neon", "xhigh", "xhigh", 262_144),
        ("google/gemini-4-neon", "max", "xhigh", 1_048_576),
        ("gemini-4-carbon", "xhigh", "high", 262_144),  # Argon and Carbon answer 400 to xhigh
    ],
)
def test_gemini_provider_sends_xhigh_only_to_the_models_that_take_it(model, effort, level, budget):
    from providers import get_provider_profile

    profile = get_provider_profile("gemini")
    if profile is None:
        pytest.skip("google model-provider plugin not installed")
    native = profile.build_extra_body(model=model, reasoning_config={"enabled": True, "effort": effort},
                                      base_url="https://generativelanguage.googleapis.com/v1beta")
    assert native["thinking_config"] == {"includeThoughts": True, "thinkingLevel": level}
    assert native.get("max_output_tokens") == budget
    hidden = profile.build_extra_body(model=model, reasoning_config={"enabled": False, "effort": effort},
                                      base_url="https://generativelanguage.googleapis.com/v1beta")
    assert hidden["thinking_config"] == {"includeThoughts": False, "thinkingLevel": "low"}


@pytest.mark.parametrize(
    "model,effort,level",
    [
        ("google/gemini-4-hydrogen", "high", "high"),
        ("google/gemini-4-hydrogen", "xhigh", "xhigh"),
        ("google/gemini-4-neon", "xhigh", "xhigh"),
        ("google/gemini-4-neon", "max", "xhigh"),
        ("google/gemini-4-neon", "ultra", "xhigh"),
        ("google/gemini-4-carbon", "xhigh", "high"),  # Argon and Carbon answer 400 to xhigh
        ("google/gemini-4-argon", "max", "high"),
    ],
)
def test_vertex_provider_sends_xhigh_only_to_the_models_that_take_it(model, effort, level):
    from providers import get_provider_profile

    profile = get_provider_profile("vertex")
    base_url = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi"
    body = profile.build_extra_body(model=model, reasoning_config={"enabled": True, "effort": effort}, base_url=base_url)
    assert body == {"extra_body": {"google": {"thinking_config": {"include_thoughts": True, "thinking_level": level}}}}
    hidden = profile.build_extra_body(model=model, reasoning_config={"enabled": False, "effort": effort}, base_url=base_url)
    assert hidden["extra_body"]["google"]["thinking_config"] == {"include_thoughts": False, "thinking_level": "low"}


@pytest.mark.parametrize(
    "model,effort,level",
    [
        # Argon documents low/medium/high and 400s on "minimal" — clamp, never forward it.
        ("gemini-4-argon", "minimal", "low"),
        ("gemini-4-argon", "low", "low"),
        ("gemini-4-argon", "medium", "medium"),
        ("gemini-4-argon", "xhigh", "high"),
        ("google/gemini-4-argon", "high", "high"),
        ("gemini-3.8-flash", "medium", "medium"),
        ("gemini-3.1-pro", "medium", "low"),  # 3 Pro stays strict (low/high)
        ("gemini-3.1-pro", "high", "high"),
        ("gemini-pro-latest", "high", "high"),
    ],
)
def test_enabled_reasoning_maps_effort_to_thinking_level_on_gemini_3_and_later(model, effort, level):
    config = _build_gemini_thinking_config(model, {"enabled": True, "effort": effort})
    assert config == {"includeThoughts": True, "thinkingLevel": level}


def test_unversioned_non_alias_gemini_ids_get_no_thinking_level():
    # Only a version >= 3 or a -latest alias earns a level; unknown ids keep the no-guess default.
    assert _build_gemini_thinking_config("gemini-exp-1206", {"effort": "high"}) == {"includeThoughts": True}
    assert _build_gemini_thinking_config("gemini-1.5-pro", {"effort": "high"}) == {"includeThoughts": True}


def test_gemini_25_effort_maps_to_bounded_thinking_budget():
    assert _build_gemini_thinking_config("gemini-2.5-flash", {"effort": "low"})["thinkingBudget"] == 1024
    assert _build_gemini_thinking_config("gemini-2.5-flash", {"effort": "high"})["thinkingBudget"] == 4096
    assert _build_gemini_thinking_config("gemini-2.5-flash", {"effort": "unknown"})["thinkingBudget"] == 2048


@pytest.mark.parametrize(
    "model",
    ["gemini-2.5-pro", "google/gemini-2.5-flash", "gemini/gemini-2.5-flash-lite", "gemini-2.5-flash-preview-09-2025"],
)
@pytest.mark.parametrize(
    "effort,budget",
    [("minimal", 512), ("low", 1024), ("medium", 2048), ("high", 4096), ("xhigh", 8192), ("max", 16384), ("ultra", 24576)],
)
def test_gemini_25_every_tier_is_bounded_and_monotonic(model, effort, budget):
    # Each step of the effort ladder spends at most its own budget on thinking; every value sits at or
    # under the smallest documented 2.5 ceiling (Flash / Flash-Lite: 24,576).
    assert _build_gemini_thinking_config(model, {"enabled": True, "effort": effort}) == {
        "includeThoughts": True,
        "thinkingBudget": budget,
    }


def test_gemini_25_unrecognised_effort_falls_back_to_the_medium_budget():
    # An effort the mapping does not know (new vocabulary, a typo) must stay bounded, not go dynamic.
    for effort in ("unknown", "persistent", ""):
        assert _build_gemini_thinking_config("gemini-2.5-pro", {"enabled": True, "effort": effort})["thinkingBudget"] == 2048


def test_gemini_25_default_effort_is_the_medium_budget_not_dynamic():
    # No explicit effort is the reported #130289 shape: reasoning enabled, effort left at its default.
    # The builder applies the same ``medium`` default it always did, now as a 2048 budget.
    assert _build_gemini_thinking_config("gemini-2.5-pro", {"enabled": True}) == {"includeThoughts": True, "thinkingBudget": 2048}


def test_vertex_provider_carries_a_positive_2_5_thinking_budget_in_snake_case():
    from providers import get_provider_profile

    profile = get_provider_profile("vertex")
    assert profile is not None
    base_url = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi"
    assert profile.build_extra_body(
        model="gemini-2.5-flash", reasoning_config={"enabled": True, "effort": "high"}, base_url=base_url
    ) == {"extra_body": {"google": {"thinking_config": {"include_thoughts": True, "thinking_budget": 4096}}}}
    assert profile.build_extra_body(
        model="gemini-2.5-pro", reasoning_config={"enabled": False}, base_url=base_url
    ) == {"extra_body": {"google": {"thinking_config": {"include_thoughts": False, "thinking_budget": 0}}}}


_HELIUM_IDS = (
    "gemini-helium",
    "google/gemini-helium",
    "gemini/gemini-helium",
    "gemini-4-helium",
    "google/gemini-4-helium",
    "gemini/gemini-4-helium",
)


@pytest.mark.parametrize(
    "model,version,uses_level,needs_ids,no_sampling",
    [
        *((mid, (4, 0), True, True, True) for mid in _HELIUM_IDS),
        ("gemini-exp-1206", (0, 0), False, False, False),
        ("gemini-1.5-pro", (1, 5), False, False, False),
        ("gemini-flash-latest", (0, 0), True, False, False),
    ],
)
def test_gemini_helium_classified_as_gemini_4_plus(model, version, uses_level, needs_ids, no_sampling):
    from agent.gemini_model_family import (
        gemini_requires_tool_call_ids,
        gemini_sampling_deprecated,
        gemini_uses_thinking_level,
        gemini_version,
    )

    assert gemini_version(model) == version
    assert gemini_uses_thinking_level(model) is uses_level
    assert gemini_requires_tool_call_ids(model) is needs_ids
    assert gemini_sampling_deprecated(model) is no_sampling


@pytest.mark.parametrize("model", ("gemini-helium", "google/gemini-4-helium"))
@pytest.mark.parametrize(
    "reasoning,shown,base_level,lifted_level",
    [
        ({"enabled": False}, False, "minimal", "minimal"),
        ({"enabled": False, "effort": "xhigh"}, False, "minimal", "minimal"),
        ({"effort": "none"}, False, "minimal", "minimal"),
        ({"enabled": True, "effort": "minimal"}, True, "minimal", "minimal"),
        ({"enabled": True, "effort": "low"}, True, "low", "low"),
        ({"enabled": True, "effort": "medium"}, True, "medium", "medium"),
        ({"enabled": True, "effort": "high"}, True, "high", "high"),
        ({"enabled": True, "effort": "xhigh"}, True, "high", "xhigh"),
        ({"enabled": True, "effort": "max"}, True, "high", "xhigh"),
        ({"enabled": True, "effort": "ultra"}, True, "high", "xhigh"),
    ],
)
def test_gemini_helium_supports_minimal_floor_and_xhigh(model, reasoning, shown, base_level, lifted_level):
    from agent.reasoning_effort import gemini_thinking_config, gemini_top_thinking_level

    base = _build_gemini_thinking_config(model, reasoning)
    assert base is not None
    assert base == {"includeThoughts": shown, "thinkingLevel": base_level}
    assert gemini_top_thinking_level(model, reasoning, base) == {"includeThoughts": shown, "thinkingLevel": lifted_level}
    assert gemini_thinking_config(model, reasoning) == {"includeThoughts": shown, "thinkingLevel": lifted_level}


@pytest.mark.parametrize("model", ("gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-neon"))
@pytest.mark.parametrize(
    "reasoning,shown",
    [({"enabled": False}, False), ({"effort": "none"}, False), ({"enabled": True, "effort": "minimal"}, True)],
)
def test_prior_gemini_4_models_keep_low_floor(model, reasoning, shown):
    from agent.reasoning_effort import gemini_thinking_config

    expected = {"includeThoughts": shown, "thinkingLevel": "low"}
    assert _build_gemini_thinking_config(model, reasoning) == expected
    assert gemini_thinking_config(model, reasoning) == expected


@pytest.mark.parametrize("model", ("google/gemini-helium", "google/gemini-4-helium"))
def test_vertex_provider_maps_gemini_helium_minimal_and_xhigh(model):
    from providers import get_provider_profile

    profile = get_provider_profile("vertex")
    assert profile is not None
    base_url = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi"
    assert profile.build_extra_body(model=model, reasoning_config={"enabled": True, "effort": "minimal"}, base_url=base_url) == {
        "extra_body": {"google": {"thinking_config": {"include_thoughts": True, "thinking_level": "minimal"}}}
    }
    assert profile.build_extra_body(model=model, reasoning_config={"enabled": True, "effort": "max"}, base_url=base_url) == {
        "extra_body": {"google": {"thinking_config": {"include_thoughts": True, "thinking_level": "xhigh"}}}
    }
    assert profile.build_extra_body(model=model, reasoning_config={"enabled": False, "effort": "xhigh"}, base_url=base_url) == {
        "extra_body": {"google": {"thinking_config": {"include_thoughts": False, "thinking_level": "minimal"}}}
    }


@pytest.mark.parametrize("model", ("gemma-4-26b-a4b-it", "google/gemma-4-31b-it"))
def test_gemma_4_gets_only_the_two_levels_it_accepts(model):
    """Gemma 4 thinks by default and 400s on ``thinkingBudget`` and on every level but minimal/high. With no
    config at all, ``/reasoning none`` did nothing and a 64-token title call spent its whole cap on thought."""
    from agent.gemini_model_family import effective_gemini_max_output_tokens

    for off in ({"enabled": False}, {"effort": "none"}, {"enabled": False, "effort": "high"}):
        config = _build_gemini_thinking_config(model, off)
        assert config == {"includeThoughts": False, "thinkingLevel": "minimal"}
        assert effective_gemini_max_output_tokens(64, config) == 64
    for effort, level in (("low", "minimal"), ("medium", "minimal"), ("high", "high"), ("max", "high")):
        assert _build_gemini_thinking_config(model, {"effort": effort}) == {"includeThoughts": True, "thinkingLevel": level}
    assert _build_gemini_thinking_config("gemma-3-27b-it", {"enabled": False}) is None


def test_gemma_4_keeps_the_output_cap_the_user_set():
    """Gemma runs on Ollama, vLLM and aggregators; a 4,096 cap sent as 65,535 can overflow a local server's window."""
    from agent.transports.chat_completions import _raise_gemini_thinking_max_tokens

    for model in ("gemma4:31b", "google/gemma-4-31b-it"):
        assert _raise_gemini_thinking_max_tokens(model, {"effort": "high"}, 4096) == 4096
    assert _raise_gemini_thinking_max_tokens("gemini-3-pro-preview", {"effort": "high"}, 4096) > 4096
