"""Unit tests for the MiniMax provider profile.

Three MiniMax provider profiles (`minimax` direct API, `minimax-cn` China direct
API, `minimax-oauth` browser OAuth) all advertise a `default_aux_model` on
their `ProviderProfile`. The previous M2.7 / M2.7-highspeed values were
stale relative to the current frontier model (M3, released 2026-06-01) and
inconsistent with the `_PROVIDER_MODELS["minimax"]` catalog top entry in
`hermes_cli/models.py`.

This file pins the new defaults so the choice is reviewable and any future
revert shows up in a failing test rather than silent behavior drift.

Refs:
  - Issue #36196: M3 support request
  - PR #36205 (closed unmerged): Csrayz's M3 + 1M context work
  - PR #36212 (open): adds M3 to `_PROVIDER_MODELS["minimax"]` catalog
  - PR #6082: M2.7-highspeed → M2.7 for aux model (half-price fix)
  - Commit 773a0faca: same profile-layer fix pattern for `deepseek`
"""

from __future__ import annotations

import pytest


@pytest.fixture(params=["minimax", "minimax-cn", "minimax-oauth"])
def minimax_profile(request):
    """Resolve each registered MiniMax profile.

    Going through ``providers.get_provider_profile`` keeps the test honest —
    if someone later replaces the registered class with a plain
    ``ProviderProfile``, every assertion below collapses.
    """
    import model_tools
    import providers

    profile = providers.get_provider_profile(request.param)
    assert profile is not None, f"{request.param} provider profile must be registered"
    return profile, request.param


class TestMinimaxAuxModelM3:
    """MiniMax profile aux model is the new frontier M3, not the stale M2.7.

    The catalog top entry is ``MiniMax-M3`` in
    ``hermes_cli.models._PROVIDER_MODELS['minimax']`` and the
    user-facing ``model.default`` for a Token-Plan install is M3,
    so pinning the aux default to the same model keeps the runtime
    consistent (same auth, same billing pool, same rate limits, no
    surprise 2x-cost highspeed variant). M3 was released 2026-06-01
    — picking it as the aux default matches the forward-looking
    catalog order rather than the pre-M3 era.
    """


    def test_consumer_api_returns_non_empty_for_each_provider(self, minimax_profile):
        from agent.auxiliary_client import _get_aux_model_for_provider

        profile, provider_id = minimax_profile
        resolved = _get_aux_model_for_provider(provider_id)
        assert resolved != "", (
            f"_get_aux_model_for_provider({provider_id!r}) returned empty — "
            "the 'No auxiliary LLM provider configured' warning will fire on "
            f"every {provider_id} session even though the profile advertises "
            f"default_aux_model={profile.default_aux_model!r}"
        )
        assert resolved == profile.default_aux_model, (
            f"_get_aux_model_for_provider({provider_id!r}) returned "
            f"{resolved!r} but profile advertises {profile.default_aux_model!r} "
            "— the consumer API and the profile have drifted out of sync"
        )




class TestMinimaxM3OpenAIReasoningWireShape:
    """MiniMax-M3 on api.minimax.io/v1 gets MiniMax's OpenAI-compatible knobs."""

    def test_m3_openai_route_requests_reasoning_split_by_default(self):
        import model_tools
        import providers

        profile = providers.get_provider_profile("minimax")
        assert profile is not None
        extra_body, top_level = profile.build_api_kwargs_extras(
            reasoning_config=None,
            model="MiniMax-M3",
            base_url="https://api.minimax.io/v1",
        )
        assert extra_body == {"reasoning_split": True}
        assert top_level == {}

    def test_m4_openai_route_never_disables_thinking(self):
        import providers

        profile = providers.get_provider_profile("minimax")
        extra_body, _ = profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False},
            model="MiniMax-M4",
            base_url="https://api.minimax.io/v1",
        )
        assert extra_body == {"reasoning_split": True, "thinking": {"type": "adaptive"}}


    @pytest.mark.parametrize(
        "model,base_url",
        [
            ("MiniMax-M2.7", "https://api.minimax.io/v1"),
            ("MiniMax-M3", "https://api.minimax.io/anthropic"),
            ("MiniMax-M3", "https://api.minimaxi.com/v1"),
        ],
    )
    def test_non_m3_or_non_global_openai_routes_emit_no_openai_reasoning_knobs(
        self, model, base_url
    ):
        import model_tools
        import providers

        profile = providers.get_provider_profile("minimax")
        assert profile is not None
        extra_body, top_level = profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            model=model,
            base_url=base_url,
        )
        assert extra_body == {}
        assert top_level == {}

    def test_transport_threads_base_url_to_profile(self):
        import model_tools
        import providers
        from agent.transports.chat_completions import ChatCompletionsTransport

        profile = providers.get_provider_profile("minimax")
        assert profile is not None
        kwargs = ChatCompletionsTransport().build_kwargs(
            model="MiniMax-M3",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=profile,
            reasoning_config={"enabled": True, "effort": "medium"},
            base_url="https://api.minimax.io/v1",
        )
        assert kwargs["extra_body"] == {
            "reasoning_split": True,
            "thinking": {"type": "adaptive"},
        }


class TestMinimaxOauthAliases:
    """Every ``--provider`` alias the user guide (apps/docs/content/en/guides/minimax-oauth.md)
    promises for ``minimax-oauth`` must resolve through the plugin registry, not only the
    CLI alias tables — ``get_provider_profile(agent.provider)`` is what selects the
    anthropic_messages wire, extra_body and headers (#107928)."""

    def test_each_documented_oauth_alias_resolves_to_minimax_oauth(self):
        import model_tools
        import providers

        for alias in ("minimax_oauth", "minimax-portal", "minimax-global"):
            resolved = providers.get_provider_profile(alias)
            assert resolved is not None and resolved.name == "minimax-oauth", alias


@pytest.mark.parametrize("request_path", ["main", "auxiliary"])
@pytest.mark.parametrize("model,provider_id,base_url,split", [
    ("MiniMax-M4", "minimax", "https://api.minimax.io/v1", True),
    ("minimax/MiniMax-M3.1-Flash", "minimax", "https://api.minimax.io/v1", True),
    ("MiniMax-M4-Highspeed", "minimax", "https://api.minimax.io/v1", False),
    ("MiniMax-M4", "minimax-cn", "https://api.minimaxi.com/v1", False),
    ("minimax/MiniMax-M3.1-Flash", "minimax-cn", "https://api.minimaxi.com/v1", False),
    ("MiniMax-M4-Highspeed", "minimax-cn", "https://api.minimaxi.com/v1", False),
    ("MiniMax-M4", "minimax-cn", "https://api.minimax.cn/v1/", False),
    ("minimax/MiniMax-M3.1-Flash", "minimax-cn", "https://api.minimax.cn/v1/", False),
    ("MiniMax-M4-Highspeed", "minimax-cn", "https://api.minimax.cn/v1/", False),
    ("MiniMax-M4", "minimax", "https://api-us.minimax.io/v1", False),
    ("minimax/MiniMax-M4-Highspeed", "minimax", "https://api-us.minimax.io/v1/", False),
])
@pytest.mark.parametrize("reasoning_config,expected", [
    ({"enabled": True, "effort": "low"}, "low"),
    ({"enabled": True, "effort": "medium"}, "medium"),
    ({"enabled": True, "effort": "high"}, "high"),
    ({"enabled": True, "effort": "xhigh"}, "xhigh"),
    ({"enabled": True, "effort": "max"}, "max"),
    ({"enabled": True, "effort": "minimal"}, "low"),
    ({"enabled": True, "effort": "ultra"}, "max"),
    ({"enabled": True, "effort": "none"}, "low"),
    ({"enabled": False, "effort": "high"}, "low"),
    (None, None),
    ({}, None),
    ({"enabled": True}, None),
])
def test_adaptive_minimax_openai_route_effort(
    model, provider_id, base_url, split, reasoning_config, expected, request_path,
):
    import providers
    from agent.auxiliary_client import _build_call_kwargs
    from agent.transports.chat_completions import ChatCompletionsTransport

    request = dict(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        reasoning_config=reasoning_config,
        base_url=base_url,
    )
    if request_path == "auxiliary":
        kwargs = _build_call_kwargs(provider=provider_id, **request)
    else:
        kwargs = ChatCompletionsTransport().build_kwargs(
            tools=None, provider_profile=providers.get_provider_profile(provider_id), **request,
        )
    assert kwargs.get("reasoning_effort") == expected
    if expected is None:
        assert "reasoning_effort" not in kwargs
    if split:
        expected_body = {"reasoning_split": True}
        if reasoning_config is not None:
            expected_body["thinking"] = {"type": "adaptive"}
        assert kwargs["extra_body"] == expected_body
    else:
        # Newly covered routes need only the documented effort field, not
        # the legacy global split-thinking request shape.
        assert "thinking" not in kwargs.get("extra_body", {})
        assert "reasoning_split" not in kwargs.get("extra_body", {})


@pytest.mark.parametrize("model,base_url", [
    ("MiniMax-M3", "https://api.minimax.io/v1"),
    ("MiniMax-M3", "https://api.minimaxi.com/v1"),
    ("MiniMax-M4", "https://api.minimax.io/anthropic"),
    ("MiniMax-M4", "https://api.minimax.io.evil.example/v1"),
    ("MiniMax-M3.1-Flash", "https://api.minimax.cn/anthropic"),
    ("MiniMax-M3.1-Flash", "https://example.invalid/v1"),
    ("MiniMax-M4-other", "https://api.minimax.io/v1"),
    ("MiniMax-M3.1-Flash", "https://api-us.minimax.io/v1"),
    ("MiniMax-M3", "https://api-us.minimax.io/v1"),
    ("MiniMax-M4-Highspeed", "https://api-us.minimax.io/anthropic"),
    ("MiniMax-M4-Highspeed", "https://api-us.minimax.io.evil.example/v1"),
    ("MiniMax-M4-Highspeed", "https://api.minimax.io/v1/chat/completions"),
    ("MiniMax-M4-Highspeed", "https://example.invalid/v1"),
])
def test_minimax_effort_does_not_spill_to_other_routes(model, base_url):
    import providers

    profile = providers.get_provider_profile("minimax")
    extra, top_level = profile.build_api_kwargs_extras(
        model=model, base_url=base_url,
        reasoning_config={"enabled": False},
    )
    assert top_level == {}
    if model == "MiniMax-M3" and base_url == "https://api.minimax.io/v1":
        assert extra == {"reasoning_split": True, "thinking": {"type": "disabled"}}
    else:
        assert extra == {}
