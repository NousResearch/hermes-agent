"""#126458: the compressor's output reservation follows the route across ``/model``, fallback and restore.

The trigger is ``threshold x (window - reserved output)``. The reservation must be the output cap the wire
sends on the route the agent runs on NOW, not the one it was built on: a native-Gemini cap kept after a
switch away halves the next model's trigger, and none kept after a switch onto native Gemini lets the
request plus its 65,535-token default exceed the window before compaction fires.

Everything runs through real owners: a real ``AIAgent`` (closed loopback / fenced hosts, nothing is sent),
the real ``switch_model``, ``_try_activate_fallback`` and ``_restore_primary_runtime``, the real
``ContextCompressor`` and ``route_plan_for_agent``. The oracle is the request the agent would send now,
built by the shipped ``_build_api_kwargs`` (and, on native Gemini, the adapter's own
``effective_gemini_max_output_tokens``); for a MoA preset it is the aggregator adapter's own request. The
profile config (``model_overrides``, ``custom_providers``, MoA presets) is a real ``config.yaml``. No mocks,
no patched functions, no source reading.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.anthropic_adapter import build_anthropic_kwargs
from agent.compaction.route_plan import route_plan_for_agent
from agent.gemini_model_family import effective_gemini_max_output_tokens
from agent.gemini_urls import is_native_gemini_base_url

_KEY = "test-key-1234567890"
_GEMINI_NATIVE_URL = "https://generativelanguage.googleapis.com/v1beta"
_ANTHROPIC_MODEL = "claude-sonnet-4-5"
# name -> (provider, model, base_url). Each sends a different output cap when ``max_tokens`` is unset:
# a native Gemini endpoint 65,535 (adapter default), nvidia its profile cap, Anthropic Messages the model's
# output ceiling, the rest none.
_ROUTES: dict[str, tuple[str, str, str]] = {
    "anthropic": ("anthropic", _ANTHROPIC_MODEL, "https://api.anthropic.com"),
    "gemini_native": ("gemini", "gemma-3-27b-it", _GEMINI_NATIVE_URL),
    "custom_gemini_native": ("custom", "gemma-3-27b-it", _GEMINI_NATIVE_URL),
    "gemini_compat": ("gemini", "gemma-3-27b-it", "https://generativelanguage.googleapis.com/v1beta/openai"),
    "openrouter": ("openrouter", "openai/gpt-4.1", "https://openrouter.ai/api/v1"),
    "nvidia": ("nvidia", "meta/llama-3.1-8b-instruct", "https://integrate.api.nvidia.com/v1"),
    "custom": ("custom", "loopback-model", "http://127.0.0.1:9/v1"),
}
_API_MODES = {"anthropic": "anthropic_messages"}  # every other route speaks chat completions
_NAMES = st.sampled_from(sorted(_ROUTES))
# Fallback entries resolve their client through the provider registry, which has no ``gemini`` row in core;
# the native Gemini endpoint is reached as a fallback through ``custom_gemini_native``.
_FALLBACK_NAMES = st.sampled_from(sorted(name for name, route in _ROUTES.items() if route[0] != "gemini"))
_MAX_TOKENS = st.sampled_from([None, None, 4096, 20_000])
_SETTINGS = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _agent(route: str, max_tokens: int | None, fallback: str | None = None, **extra: Any) -> Any:
    from run_agent import AIAgent

    provider, model, base_url = _ROUTES[route]
    fallback_model = None
    if fallback is not None:
        fb_provider, fb_model, fb_base_url = _ROUTES[fallback]
        fallback_model = {"provider": fb_provider, "model": fb_model, "base_url": fb_base_url, "api_key": _KEY}
    agent = AIAgent(
        api_key=_KEY, base_url=base_url, provider=provider, model=model, max_tokens=max_tokens, quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[], fallback_model=fallback_model, **extra,
    )
    return agent


def _switch(agent: Any, route: str) -> None:
    provider, model, base_url = _ROUTES[route]
    agent.switch_model(model, provider, api_key=_KEY, base_url=base_url,
                       api_mode=_API_MODES.get(route, "chat_completions"))


def _wire_output_cap(agent: Any) -> int | None:
    """The output cap the request the agent would send now carves out of the window."""
    kwargs = agent._build_api_kwargs([{"role": "user", "content": "hello"}])
    sent = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
    if is_native_gemini_base_url(agent.base_url):
        return effective_gemini_max_output_tokens(sent, None)
    return sent


def _assert_reservation_follows_route(agent: Any) -> None:
    cc = agent.context_compressor
    cap = _wire_output_cap(agent)
    assert cc.max_tokens == cap, (agent.provider, agent.base_url, cc.max_tokens, cap)
    # Every consumer reads the same budget: the route plan's input window is the window minus that cap
    # (the whole window when the cap would leave nothing), and the trigger sits inside it.
    left = cc.context_length - (cap or 0)
    expected_input = left if left > 0 else cc.context_length
    plan = route_plan_for_agent(agent)
    assert plan.input_window == expected_input
    assert plan.threshold_tokens == cc.threshold_tokens <= expected_input


def _isolated_home(mp: pytest.MonkeyPatch, homes: pytest.TempPathFactory, config: str = "") -> None:
    """A fresh profile home per example (credential cooldowns from one swap must not reach the next), with
    *config* as its ``config.yaml``. Left for pytest to clean up: the agent's log handler may still be
    writing into it when the example ends."""
    home = homes.mktemp("hermes_home")
    if config:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    mp.setenv("HERMES_HOME", str(home))


@_SETTINGS
@given(start=_NAMES, path=st.lists(_NAMES, min_size=1, max_size=3), max_tokens=_MAX_TOKENS)
def test_reservation_is_the_wire_cap_after_every_model_switch(
    tmp_path_factory: pytest.TempPathFactory, start: str, path: list[str], max_tokens: int | None,
):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        agent = _agent(start, max_tokens)
        _assert_reservation_follows_route(agent)
        for route in path:
            _switch(agent, route)
            _assert_reservation_follows_route(agent)


@_SETTINGS
@given(primary=_NAMES, fallback=_FALLBACK_NAMES, max_tokens=_MAX_TOKENS)
def test_reservation_follows_fallback_and_primary_restore(
    tmp_path_factory: pytest.TempPathFactory, primary: str, fallback: str, max_tokens: int | None,
):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        agent = _agent(primary, max_tokens, fallback=fallback)
        start_reservation = agent.context_compressor.max_tokens
        _assert_reservation_follows_route(agent)
        activated = agent._try_activate_fallback()
        # Only an entry on the very backend that failed (same model at the same endpoint) is skipped; any
        # other swap must happen, or the property is vacuous.
        assert activated or _ROUTES[primary][1:] == _ROUTES[fallback][1:]
        if activated:
            assert agent.provider == _ROUTES[fallback][0]
            _assert_reservation_follows_route(agent)
            agent._restore_primary_runtime()
            assert agent.provider == _ROUTES[primary][0]
        _assert_reservation_follows_route(agent)
        assert agent.context_compressor.max_tokens == start_reservation


def test_issue_repro_native_gemini_cap_does_not_outlive_a_switch_away_and_is_installed_on_return(tmp_path_factory: pytest.TempPathFactory):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        agent = _agent("gemini_native", None)
        assert agent.context_compressor.max_tokens == 65_535
        agent.switch_model("openai/gpt-4.1", "openrouter", api_key=_KEY, base_url=_ROUTES["openrouter"][2],
                           api_mode="chat_completions")
        assert agent.context_compressor.max_tokens is None
        agent.switch_model("gemma-3-27b-it", "gemini", api_key=_KEY, base_url=_ROUTES["gemini_native"][2],
                           api_mode="chat_completions")
        assert agent.context_compressor.max_tokens == 65_535


def test_issue_repro_fallback_installs_the_fallback_cap_and_restore_puts_the_primary_cap_back(tmp_path_factory: pytest.TempPathFactory):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        agent = _agent("gemini_native", None, fallback="nvidia")
        assert agent.context_compressor.max_tokens == 65_535
        assert agent._try_activate_fallback() is True
        assert agent.provider == "nvidia"
        assert agent.context_compressor.max_tokens == 16_384
        agent._restore_primary_runtime()
        assert agent.provider == "gemini"
        assert agent.context_compressor.max_tokens == 65_535


def test_provider_profile_cap_is_reserved_at_build_time_on_the_chat_completions_wire(tmp_path_factory: pytest.TempPathFactory):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        agent = _agent("nvidia", None)
        assert agent.context_compressor.max_tokens == _wire_output_cap(agent) == 16_384


def test_issue_repro_fallback_onto_anthropic_messages_reserves_the_adapters_default_cap(
    tmp_path_factory: pytest.TempPathFactory,
):
    """Native Gemini -> Claude on the Messages wire: the adapter sends the model's output ceiling when
    ``max_tokens`` is unset, so the reservation is that ceiling, not none (review 5083810162)."""
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        agent = _agent("gemini_native", None, fallback="anthropic")
        assert agent._try_activate_fallback() is True
        assert agent.api_mode == "anthropic_messages"
        assert agent.context_compressor.max_tokens == _wire_output_cap(agent) == 64_000
        agent._restore_primary_runtime()
        assert agent.context_compressor.max_tokens == 65_535


# -- the request's cap after request_overrides and unsupported_params (reviews 5083778282, 5083810171) -------

_CAPPED = ("nvidia", "openrouter", "gemini_native", "custom")


def _model_overrides(route: str) -> str:
    provider, model, _ = _ROUTES[route]
    return (f"model_overrides:\n  {provider}:\n    {model}:\n"
            "      unsupported_params: [max_tokens, max_completion_tokens]\n")


@_SETTINGS
@given(route=st.sampled_from(_CAPPED), max_tokens=_MAX_TOKENS, override=st.sampled_from([None, 4096, 30_000]),
       dropped=st.booleans(), away=_NAMES)
def test_reservation_is_the_cap_left_after_request_overrides_and_unsupported_params(
    tmp_path_factory: pytest.TempPathFactory, route: str, max_tokens: int | None, override: int | None,
    dropped: bool, away: str,
):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory, _model_overrides(route) if dropped else "")
        overrides = {"max_tokens": override} if override is not None else None
        agent = _agent(route, max_tokens, request_overrides=overrides)
        _assert_reservation_follows_route(agent)
        _switch(agent, away)
        _assert_reservation_follows_route(agent)
        _switch(agent, route)
        _assert_reservation_follows_route(agent)


def test_issue_repro_nvidia_cap_removed_or_lowered_by_config_is_not_reserved(tmp_path_factory: pytest.TempPathFactory):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory, _model_overrides("nvidia"))
        dropped = _agent("nvidia", None)
        assert dropped.context_compressor.max_tokens is None and _wire_output_cap(dropped) is None
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        lowered = _agent("nvidia", None, request_overrides={"max_tokens": 4096})
        assert lowered.context_compressor.max_tokens == _wire_output_cap(lowered) == 4096


# -- a MoA preset reserves what its aggregator call sends (review 5083810162) -------------------------------

_MOA_CONFIG = f"""custom_providers:
  - name: gemnative
    base_url: {_GEMINI_NATIVE_URL}
    api_key: {_KEY}
    model: gemma-3-27b-it
  - name: loop
    base_url: http://127.0.0.1:9/v1
    api_key: {_KEY}
    model: loopback-model
moa:
  presets:
    claude_agg:
      reference_models: []
      aggregator: {{provider: anthropic, model: {_ANTHROPIC_MODEL}}}
    gemini_agg:
      reference_models: []
      aggregator: {{provider: "custom:gemnative", model: gemma-3-27b-it}}
    loop_agg:
      reference_models: []
      aggregator: {{provider: "custom:loop", model: loopback-model}}
"""


def _aggregator_request_cap(preset: str, max_tokens: int | None) -> int | None:
    """The cap the aggregator's own adapter sends for a ``call_llm(max_tokens=...)``."""
    if preset == "claude_agg":
        return build_anthropic_kwargs(model=_ANTHROPIC_MODEL, messages=[{"role": "user", "content": "hi"}],
                                      tools=None, max_tokens=max_tokens, reasoning_config=None)["max_tokens"]
    if preset == "gemini_agg":
        return effective_gemini_max_output_tokens(max_tokens, None)
    return max_tokens


@_SETTINGS
@given(start=_NAMES, presets=st.lists(st.sampled_from(["claude_agg", "gemini_agg", "loop_agg"]), min_size=1,
                                      max_size=3), max_tokens=_MAX_TOKENS)
def test_moa_preset_reserves_its_aggregator_requests_cap(
    tmp_path_factory: pytest.TempPathFactory, start: str, presets: list[str], max_tokens: int | None,
):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory, _MOA_CONFIG)
        mp.setenv("ANTHROPIC_API_KEY", "sk-ant-" + _KEY)
        agent = _agent(start, max_tokens)
        for preset in presets:
            agent.switch_model(preset, "moa", api_key="moa", base_url="moa://local", api_mode="chat_completions")
            assert agent.provider == "moa"
            cc = agent.context_compressor
            assert cc.max_tokens == _aggregator_request_cap(preset, max_tokens), (preset, cc.max_tokens)
            left = cc.context_length - (cc.max_tokens or 0)
            assert route_plan_for_agent(agent).input_window == (left if left > 0 else cc.context_length)
        _switch(agent, start)
        _assert_reservation_follows_route(agent)
