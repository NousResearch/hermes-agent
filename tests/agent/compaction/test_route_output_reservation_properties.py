"""#126458: the compressor's output reservation follows the route across ``/model``, fallback and restore.

The trigger is ``threshold x (window - reserved output)``. The reservation must be the output cap the wire
sends on the route the agent runs on NOW, not the one it was built on: a native-Gemini cap kept after a
switch away halves the next model's trigger, and none kept after a switch onto native Gemini lets the
request plus its 65,535-token default exceed the window before compaction fires.

Everything runs through real owners: a real ``AIAgent`` (closed loopback / fenced hosts, nothing is sent),
the real ``switch_model``, ``_try_activate_fallback`` and ``_restore_primary_runtime``, the real
``ContextCompressor`` and ``route_plan_for_agent``. The oracle is the request the agent would send now,
built by the shipped ``_build_api_kwargs`` (and, on native Gemini, the adapter's own
``effective_gemini_max_output_tokens``). No mocks, no patched functions, no source reading.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.route_plan import route_plan_for_agent
from agent.gemini_model_family import effective_gemini_max_output_tokens
from agent.gemini_urls import is_native_gemini_base_url

_KEY = "test-key-1234567890"
_GEMINI_NATIVE_URL = "https://generativelanguage.googleapis.com/v1beta"
# name -> (provider, model, base_url). Each sends a different output cap when ``max_tokens`` is unset:
# a native Gemini endpoint 65,535 (adapter default), nvidia its profile cap, the rest none.
_ROUTES: dict[str, tuple[str, str, str]] = {
    "gemini_native": ("gemini", "gemma-3-27b-it", _GEMINI_NATIVE_URL),
    "custom_gemini_native": ("custom", "gemma-3-27b-it", _GEMINI_NATIVE_URL),
    "gemini_compat": ("gemini", "gemma-3-27b-it", "https://generativelanguage.googleapis.com/v1beta/openai"),
    "openrouter": ("openrouter", "openai/gpt-4.1", "https://openrouter.ai/api/v1"),
    "nvidia": ("nvidia", "meta/llama-3.1-8b-instruct", "https://integrate.api.nvidia.com/v1"),
    "custom": ("custom", "loopback-model", "http://127.0.0.1:9/v1"),
}
_NAMES = st.sampled_from(sorted(_ROUTES))
# Fallback entries resolve their client through the provider registry, which has no ``gemini`` row in core;
# the native Gemini endpoint is reached as a fallback through ``custom_gemini_native``.
_FALLBACK_NAMES = st.sampled_from(sorted(name for name, route in _ROUTES.items() if route[0] != "gemini"))
_MAX_TOKENS = st.sampled_from([None, None, 4096, 20_000])
_SETTINGS = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _agent(route: str, max_tokens: int | None, fallback: str | None = None) -> Any:
    from run_agent import AIAgent

    provider, model, base_url = _ROUTES[route]
    fallback_model = None
    if fallback is not None:
        fb_provider, fb_model, fb_base_url = _ROUTES[fallback]
        fallback_model = {"provider": fb_provider, "model": fb_model, "base_url": fb_base_url, "api_key": _KEY}
    agent = AIAgent(
        api_key=_KEY, base_url=base_url, provider=provider, model=model, max_tokens=max_tokens, quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[], fallback_model=fallback_model,
    )
    return agent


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


def _isolated_home(mp: pytest.MonkeyPatch, homes: pytest.TempPathFactory) -> None:
    """A fresh profile home per example (credential cooldowns from one swap must not reach the next). Left
    for pytest to clean up: the agent's log handler may still be writing into it when the example ends."""
    mp.setenv("HERMES_HOME", str(homes.mktemp("hermes_home")))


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
            provider, model, base_url = _ROUTES[route]
            agent.switch_model(model, provider, api_key=_KEY, base_url=base_url, api_mode="chat_completions")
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
        # Only an entry on the very backend that failed is skipped; any other swap must happen, or the
        # property is vacuous.
        assert activated or _ROUTES[primary] == _ROUTES[fallback]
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
