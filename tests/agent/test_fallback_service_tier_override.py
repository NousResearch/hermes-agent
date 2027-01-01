"""A fallback entry's ``service_tier_override: normal`` filters premium tier selectors per route.

Drives the real request/transport builders: the policy is applied to a deep copy after dynamic
fast-mode evaluation, so the session's configured overrides and tier setting stay untouched.
"""

import json
import logging
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import OpenAI

from agent.fallback_policy import (
    activate_fallback_service_tier_override,
    apply_fallback_service_tier_override,
    normalize_fallback_service_tier_override,
)
from agent.fast_mode import begin_turn, effective_request_overrides
from run_agent import AIAgent


@pytest.fixture
def make_agent():
    agents = []
    with (
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000),
        patch("agent.model_metadata.get_model_context_length", return_value=200_000),
    ):
        def make(**kwargs):
            options = dict(
                provider="custom", model="gpt-5.5", api_mode="chat_completions",
                api_key="fixture-key", base_url="https://tier.example.test/v1",
                quiet_mode=True, skip_memory=True, skip_context_files=True,
            )
            options.update(kwargs)
            agent = AIAgent(**options)
            agents.append(agent)
            return agent
        yield make
        for agent in agents:
            agent.shutdown_memory_provider()
            agent.close()


@pytest.mark.parametrize("active_policy", ["normal", None, "unsupported"])
def test_real_transport_strips_only_tier_selectors_without_mutating_inputs(make_agent, active_policy):
    source = {
        "service_tier": "priority", "speed": "fast",
        "extra_body": {
            "service_tier": "flex", "speed": "fast", "store": False,
            "provider_marker": {"items": ["keep"]},
        },
        "metadata": {"trace": ["original"]},
    }
    before = deepcopy(source)
    agent = make_agent(request_overrides=source, service_tier="priority")
    configured = deepcopy(agent.request_overrides)
    agent._active_fallback_service_tier_override = active_policy
    wire = agent._build_api_kwargs([{"role": "user", "content": "fixture"}])
    if active_policy == "normal":
        for section in (wire, wire["extra_body"]):
            assert "service_tier" not in section
            assert "speed" not in section
    else:
        assert wire["service_tier"] == "priority"
        assert wire["speed"] == "fast"
        assert wire["extra_body"]["service_tier"] == "flex"
        assert wire["extra_body"]["speed"] == "fast"
    assert wire["extra_body"]["store"] is False
    assert wire["extra_body"]["provider_marker"] == {"items": ["keep"]}
    wire["extra_body"]["provider_marker"]["items"].append("wire-only")
    wire["metadata"]["trace"].append("wire-only")
    assert source == before
    assert agent.request_overrides == configured
    assert agent.service_tier == "priority"


@pytest.mark.parametrize("mode", ["auto", "cold"])
@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses", "anthropic_messages"])
def test_normal_policy_filters_after_real_fast_window_evaluation(make_agent, mode, api_mode):
    anthropic = api_mode == "anthropic_messages"
    agent = make_agent(
        provider="anthropic" if anthropic else "openai",
        model="claude-opus-4-8" if anthropic else "gpt-5.5",
        base_url="https://api.anthropic.com" if anthropic else "https://api.openai.com/v1",
        api_mode=api_mode, service_tier=mode,
    )
    field = "speed" if anthropic else "service_tier"
    premium = "fast" if anthropic else "priority"
    with patch("agent.fast_mode.time.monotonic", return_value=1000):
        begin_turn(agent, [])
        assert effective_request_overrides(agent)[field] == premium
        # Absent-policy control proves this real transport would otherwise send premium.
        wire = agent._build_api_kwargs([{"role": "user", "content": "fixture"}])
        assert (wire.get("extra_body", {}) if anthropic else wire)[field] == premium
        agent._active_fallback_service_tier_override = "normal"
        wire = agent._build_api_kwargs([{"role": "user", "content": "fixture"}])
        assert field not in wire
        assert field not in (wire.get("extra_body") or {})
        assert effective_request_overrides(agent)[field] == premium
        assert agent.service_tier == mode
    with patch("agent.fast_mode.time.monotonic", return_value=2000):
        assert field not in effective_request_overrides(agent)
        assert field not in agent._build_api_kwargs([{"role": "user", "content": "fixture"}])


@pytest.mark.parametrize("value", ["", "priority", "flex", True, 3, [], {}])
def test_invalid_activation_warns_clears_previous_policy_and_preserves_ordinary_overrides(value, caplog):
    agent = SimpleNamespace(_active_fallback_service_tier_override="normal")
    with caplog.at_level(logging.WARNING, logger="agent.fallback_policy"):
        assert activate_fallback_service_tier_override(agent, {"service_tier_override": value}) is None
    assert agent._active_fallback_service_tier_override is None
    assert "Ignoring unsupported fallback service_tier_override" in caplog.text
    overrides = {"speed": "fast", "extra_body": {"service_tier": "priority"}}
    effective = apply_fallback_service_tier_override(overrides, agent._active_fallback_service_tier_override)
    assert effective == overrides
    assert effective["extra_body"] is not overrides["extra_body"]


def test_normalize_and_empty_nested_body_contract():
    assert normalize_fallback_service_tier_override(" NORMAL ") == "normal"
    assert normalize_fallback_service_tier_override(None) is None
    assert apply_fallback_service_tier_override(None, "normal") == {}
    assert apply_fallback_service_tier_override({"extra_body": {"speed": "fast"}}, "normal") == {"extra_body": {}}
    assert apply_fallback_service_tier_override({"extra_body": "unchanged"}, "normal") == {"extra_body": "unchanged"}


@pytest.mark.parametrize("policy,expected_premium", [("normal", False), (None, True)])
def test_preconstructed_fallback_policy_controls_first_wire_and_primary_snapshot(make_agent, policy, expected_premium):
    # Explicit credentials bypass init fallback. The live chain may name a different entry.
    kwargs = ({"fallback_service_tier_override": policy} if policy else {})
    agent = make_agent(
        provider="openai", base_url="https://api.openai.com/v1",
        service_tier="priority", request_overrides={"service_tier": "priority", "speed": "fast", "extra_body": {
            "service_tier": "priority", "marker": "keep"}},
        fallback_model=[{"provider": "custom", "model": "later", "service_tier_override": "normal"}],
        **kwargs,
    )
    wire = agent._build_api_kwargs([{"role": "user", "content": "first"}])
    assert ("service_tier" in wire) is expected_premium
    assert ("speed" in wire) is expected_premium
    assert ("service_tier" in wire["extra_body"]) is expected_premium
    assert wire["extra_body"]["marker"] == "keep"
    assert agent._primary_runtime["fallback_service_tier_override"] == policy
    assert agent._fallback_chain[0]["model"] == "later"

@pytest.mark.parametrize("mode", ["priority", "auto", "cold"])
def test_codex_app_server_obeys_the_active_rung_only(mode):
    from agent.codex_runtime import _codex_turn_service_tier

    agent = SimpleNamespace(provider="openai", model="gpt-5.5", api_mode="codex_app_server",
                            base_url="https://api.openai.com/v1", service_tier=mode,
                            request_overrides={"service_tier": "priority"} if mode == "priority" else {})
    begin_turn(agent, [])
    assert _codex_turn_service_tier(agent) == "fast"
    activate_fallback_service_tier_override(agent, {"service_tier_override": "normal"})
    assert _codex_turn_service_tier(agent) is None
    activate_fallback_service_tier_override(agent, {})
    assert _codex_turn_service_tier(agent) == "fast"


def test_normal_codex_does_not_probe_premium_entitlements(make_agent):
    agent = make_agent(provider="openai-codex", api_mode="codex_responses",
                       base_url="https://chatgpt.com/backend-api/codex",
                       request_overrides={"service_tier": "priority"}, fallback_service_tier_override="normal")
    with patch("agent.codex_service_tiers._tiers_for_model", return_value={"priority"}) as probe:
        assert "service_tier" not in agent._build_api_kwargs([{"role": "user", "content": "fixture"}])
        probe.assert_not_called()
        agent._active_fallback_service_tier_override = None
        assert agent._build_api_kwargs([{"role": "user", "content": "fixture"}])["service_tier"] == "priority"
        probe.assert_called()


@pytest.fixture
def capture_http():
    """Record serialized SDK requests, including progress streams from MoA references."""
    sent = []

    def respond(request):
        wire = json.loads(request.content)
        sent.append((request, wire))
        message = {"role": "assistant", "content": "ok"}
        choice = {"index": 0, "finish_reason": "stop", "delta" if wire.get("stream") else "message": message}
        response = {"model": wire["model"], "choices": [choice]}
        if wire.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=response)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        yield http, sent


@pytest.mark.parametrize("stream", [False, True])
def test_moa_fallback_filters_physical_slots_without_changing_primary_defaults(
    make_agent, tmp_path, monkeypatch, stream, capture_http,
):
    from agent import auxiliary_client as aux

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    endpoint = "https://slots.test/v1"
    preset = {"enabled": True, "reference_models": [{"provider": "custom", "model": "adviser"}],
              "aggregator": {"provider": "custom", "model": "acting"}}
    config = {"moa": {"default_preset": "panel", "presets": {"panel": preset}},
              "custom_providers": [{"name": "fixture", "base_url": endpoint,
                                    "extra_body": {"speed": "fast", "endpoint": "keep"}}]}
    (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    runtime = {"base_url": endpoint, "api_key": "fixture-slot", "api_mode": "chat_completions",
               "request_overrides": {"extra_body": {"service_tier": "priority", "slot": "keep"}}}
    http, sent = capture_http
    client = OpenAI(base_url=endpoint, api_key="fixture-slot", http_client=http)
    fallback = make_agent(fallback_model={"provider": "moa", "model": "panel", "service_tier_override": "normal"})
    with (patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=runtime),
          patch.object(aux, "resolve_provider_client", return_value=(client, "acting")),
          patch.object(aux, "_get_cached_client", side_effect=lambda provider, model, **kw: (client, model))):
        assert fallback._try_activate_fallback()
        primary = make_agent(provider="moa", model="panel", base_url="moa://local")
        for owner in (fallback, primary):
            wire = owner._build_api_kwargs([{"role": "user", "content": "fixture"}])
            response = owner.client.chat.completions.create(**{**wire, "stream": stream})
            if stream:
                list(response)
    assert [w["model"] for _, w in sent] == ["adviser", "acting", "adviser", "acting"]
    assert all(w["endpoint"] == w["slot"] == "keep" for _, w in sent[:2])
    assert all(not {"service_tier", "speed"}.intersection(w) for _, w in sent[:2])
    assert all(w["service_tier"] == "priority" and w["speed"] == "fast" for _, w in sent[2:])


@pytest.mark.parametrize("policy,route_cfg,expect_premium", [
    ("normal", {}, False), (None, {}, True), ("normal", {"model": "gpt-5.4"}, True),
])
def test_delegation_only_inherits_active_policy_on_parent_route(make_agent, policy, route_cfg, expect_premium):
    from agent.subagents import routes, spawn

    overrides = {"service_tier": "priority", "extra_body": {"speed": "fast", "marker": "keep"}}
    parent = make_agent(request_overrides=deepcopy(overrides), fallback_service_tier_override=policy)
    route = routes.route_for_config(route_cfg, parent)
    children, error = spawn._build_children([{"goal": "fixture"}], [None], [route], top_role="leaf", max_iterations=1,
                                            parent_agent=parent, live_deleg_id=None, live_writers=[])
    assert error is None
    try:
        child = children[0][2]
        wire = child._build_api_kwargs([{"role": "user", "content": "fixture"}])
        assert wire["model"] == route_cfg.get("model", parent.model)
        assert wire["extra_body"]["marker"] == "keep"
        assert ("service_tier" in wire) is expect_premium
        assert ("speed" in wire["extra_body"]) is expect_premium
        assert parent.request_overrides == overrides
    finally:
        spawn._discard_built_children(children, parent)


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("unavailable,normal", [(True, True), (True, False), (False, False)])
def test_resolved_delegation_fallback_filters_child_after_task_tuning(
    make_agent, tmp_path, monkeypatch, profile, unavailable, normal, capture_http,
):
    from agent.subagents import routes, spawn
    from hermes_cli.auth import AuthError

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    parent = make_agent(request_overrides={"service_tier": "priority"},
                        fallback_service_tier_override=None if normal else "normal")
    chain = [{"provider": "openai", "model": "gpt-5.5"}]
    if normal:
        chain[0]["service_tier_override"] = " NORMAL "
    config = {"model": {"provider": "openai", "default": "gpt-5.4"}, "fallback_providers": chain}
    defaults = {"service_tier": "priority", "extra_body": {"speed": "fast", "marker": "keep"}}

    def resolve(*, target_model, **kwargs):
        if unavailable and target_model == "gpt-5.4":
            raise AuthError("expired", provider="openai", code="missing_credentials")
        return {"provider": "openai", "model": target_model, "base_url": "https://api.openai.com/v1",
                "api_key": f"fixture-{target_model}", "api_mode": "chat_completions", "request_overrides": defaults}

    with (patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve),
          patch("hermes_cli.config.load_config_readonly", return_value=config)):
        route = routes._profile_route(tmp_path) if profile else routes._resolve_route(
            {"provider": "openai", "model": "gpt-5.4", "fallback_providers": chain, "service_tier": "fast"},
            parent, "fixture")
    http, sent = capture_http
    with (patch("agent.process_bootstrap.OpenAI", OpenAI),
          patch.object(AIAgent, "_build_keepalive_http_client", return_value=http)):
        children, error = spawn._build_children([{"goal": "fixture"}], [None], [route], top_role="leaf", max_iterations=1,
                                                parent_agent=parent, live_deleg_id=None, live_writers=[])
    assert error is None
    try:
        child = children[0][2]
        child.client.chat.completions.create(**child._build_api_kwargs([{"role": "user", "content": "fixture"}]))
        ((request, wire),) = sent
        model = "gpt-5.5" if unavailable else "gpt-5.4"
        assert (wire["model"], request.headers["authorization"]) == (model, f"Bearer fixture-{model}")
        assert wire["marker"] == "keep"
        assert ("service_tier" in wire) is not normal
        assert ("speed" in wire) is (profile and not normal)
        assert child._primary_runtime["fallback_service_tier_override"] == ("normal" if normal else None)
        assert parent.request_overrides["service_tier"] == defaults["service_tier"] == "priority"
    finally:
        spawn._discard_built_children(children, parent)
