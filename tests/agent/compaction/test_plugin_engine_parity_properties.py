"""Plugin context engines get the same compaction behaviour as the built-in compressor, in process and hosted.

A plugin engine implements only the ``ContextEngine`` contract; under ``plugins.isolation: host`` Hermes
holds a proxy whose members run in the plugin host. Three paths assumed more than that:

* The hosted proxy forwarded the engine's ``compaction_session`` to the plugin host, which returned an
  opaque placeholder for that Hermes-side session, so overflow recovery could not adopt a provider-stated
  window (#176903).
* The idle-compaction gate read ``summary_target_ratio``, a built-in compressor knob, and aborted the whole
  turn on an engine without it (#161578).
* The TUI/Desktop live ``compression.*`` hot-reload wrote compressor-only knobs onto the engine and then
  called a compressor-only method, so every config edit failed on a plugin engine (#103410).

Plain-Python engines and the real plugin-host proxy (its child runtime's handlers run in-process); no mocks.
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import hermes_cli.config as hc

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.route_plan import summary_floor_tokens
from agent.compaction.session import CompactionSession
from agent.compaction.turn.preflight_flow import idle_compaction_admission, overflow_noop_deferral_reason
from agent.compaction.turn.runtime_bridge import agent_compaction_session, reset_engine_compaction_session
from agent.compaction.context_compressor import ContextCompressor
from agent.context_engine import ContextEngine
from agent.prompt_cache_lifecycle.edge import _grew_enough
from agent.turn_overflow import _adopt_provider_context_limit
from tui_gateway import server
from tui_gateway.session_compression import _apply_live_compression_config, _tui_compression_config_signature

_LOCAL_ROUTE = "http://127.0.0.1:9/v1"  # a route only a test custom provider serves (no network)

_EXAMPLES = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


class PluginEngine(ContextEngine):
    """The contract and nothing more: no ``summary_target_ratio``, no compressor internals."""

    name = "plugin-engine"

    def __init__(self, context_length: int = 200_000, threshold_tokens: int = 150_000) -> None:
        self.context_length = context_length
        self.threshold_tokens = threshold_tokens
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, Any]]:
        return messages

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        self.context_length = context_length


class RatioEngine(PluginEngine):
    """A plugin engine that publishes its own ``summary_target_ratio`` (any value)."""

    def __init__(self, ratio: Any, threshold_tokens: Any = 150_000) -> None:
        super().__init__(threshold_tokens=threshold_tokens)
        self.summary_target_ratio = ratio


def _hosted(engine: ContextEngine, home: Path) -> Any:
    """The proxy the plugin host builds under ``plugins.isolation: host``; requests go straight to the
    child runtime's own handlers in-process."""
    from hermes_cli.plugin_host import PluginHost
    from hermes_cli.plugin_host_child import HostRuntime

    runtime = HostRuntime.__new__(HostRuntime)
    runtime.refs, runtime.owners = {}, {}
    runtime._ids, runtime._lock = itertools.count(1), threading.Lock()
    ref = runtime._describe_object("engine-plugin", engine)
    host = PluginHost(SimpleNamespace(home_path=home, owner_home=home, _plugins={}))
    host._channel = cast(Any, SimpleNamespace(call=lambda m, p, timeout=None: getattr(runtime, f"op_{m}")(p), closed_reason=None))
    return host._object_proxy(ref, ContextEngine)


def _overflow_agent(engine: Any) -> SimpleNamespace:
    return SimpleNamespace(model="m", provider="p", api_mode="chat_completions", base_url="https://example.invalid",
                           context_compressor=engine, _buffer_vprint=lambda *a: None, log_prefix="", session_id="s",
                           api_key="", tools=None)


def _adopt(engine: Any, stated: int, old_ctx: int) -> int | None:
    recovery = cast(Any, SimpleNamespace(agent=_overflow_agent(engine), approx_tokens=old_ctx,
                                         request_tokens=lambda: old_ctx))
    return _adopt_provider_context_limit(recovery,
                                         f"maximum context length is {stated} tokens", old_ctx)


# --- #176903: the compaction session is host state, even for a hosted engine -----------------------------------


@_EXAMPLES
@given(window=st.integers(16_000, 2_000_000), ratio=st.floats(0.3, 0.95), cut=st.floats(0.05, 0.95))
def test_hosted_engine_adopts_a_stated_window_like_an_in_process_one(tmp_path, window, ratio, cut):
    stated = max(1_000, int(window * cut))
    local, plugin = PluginEngine(window, int(window * ratio)), PluginEngine(window, int(window * ratio))
    proxy = _hosted(plugin, tmp_path)

    expected = _adopt(local, stated, window)
    assert _adopt(proxy, stated, window) == expected
    assert proxy.context_length == plugin.context_length == local.context_length


def test_hosted_engine_session_is_a_real_stable_host_session(tmp_path):
    plugin = PluginEngine(200_000, 150_000)
    proxy = _hosted(plugin, tmp_path)
    agent = _overflow_agent(proxy)

    session = agent_compaction_session(agent)
    assert type(session) is CompactionSession
    assert proxy.compaction_session is session  # one host-side session, latches survive between reads
    assert session.policy.context_length == 200_000

    session.on_overflow("maximum context length is 96000 tokens", 180_000, now_monotonic=0.0, now_wall=0.0)
    assert session.policy.context_length == 96_000
    reset_engine_compaction_session(proxy)  # the session boundary reaches the host-side session
    assert proxy.compaction_session is session
    assert session.policy.context_length == 200_000
    # The plugin's own object never held a host session.
    assert "_compaction_session" not in vars(plugin)


def test_hosted_engine_overflow_deferral_reads_the_host_session(tmp_path):
    agent = _overflow_agent(_hosted(PluginEngine(200_000, 150_000), tmp_path))
    reason = overflow_noop_deferral_reason(agent, 250_000, "lock")
    assert reason is None or isinstance(reason, str)


def test_hosted_proxy_still_forwards_the_plugin_s_own_members(tmp_path):
    plugin = PluginEngine(123_000, 99_000)
    proxy = _hosted(plugin, tmp_path)
    proxy.update_model("m", 64_000)
    assert plugin.context_length == proxy.context_length == 64_000
    assert proxy.threshold_tokens == 99_000


def test_in_process_engine_keeps_its_own_session_property():
    engine = PluginEngine()
    assert agent_compaction_session(SimpleNamespace(context_compressor=engine)) is engine.compaction_session


# --- #161578: the idle floor is 0 for an engine without the compressor's ratio ----------------------------------


_NON_RATIO = st.one_of(
    st.none(), st.booleans(), st.text(max_size=5), st.just(float("nan")), st.just(float("inf")),
    st.just(float("-inf")), st.lists(st.integers(), max_size=2),
)


def _idle_agent(engine: Any) -> SimpleNamespace:
    return SimpleNamespace(context_compressor=engine, compression_enabled=True,
                           compression_idle_compact_after_seconds=1800, tools=None, _usage_anchor=None,
                           model="m", provider="p", api_mode="chat_completions", base_url="https://example.invalid")


_MESSAGES = [{"role": "user", "content": "alpha " * 3000}, {"role": "assistant", "content": "beta " * 3000}]


@_EXAMPLES
@given(threshold=st.integers(0, 2_000_000))
def test_idle_gate_admits_a_plugin_engine_without_a_ratio(threshold):
    admission = idle_compaction_admission(_idle_agent(PluginEngine(threshold_tokens=threshold)), _MESSAGES, "sys", 4_000.0)
    assert admission is not None
    assert admission.floor_tokens == 0


@_EXAMPLES
@given(ratio=_NON_RATIO, threshold=st.one_of(st.integers(0, 2_000_000), _NON_RATIO))
def test_non_numeric_ratio_or_threshold_has_no_floor(ratio, threshold):
    assert summary_floor_tokens(RatioEngine(ratio, threshold)) == 0


_NON_FINITE = [float("inf"), float("-inf"), float("nan")]


@pytest.mark.parametrize("bad", _NON_FINITE)
def test_non_finite_ratio_or_threshold_floor_is_zero(bad):
    assert summary_floor_tokens(RatioEngine(bad, 150_000)) == 0
    assert summary_floor_tokens(RatioEngine(0.2, bad)) == 0
    assert summary_floor_tokens(RatioEngine(bad, bad)) == 0


@_EXAMPLES
@given(ratio=st.floats(), threshold=st.one_of(st.floats(), st.integers(-10, 2_000_000)))
def test_floor_never_raises_and_is_never_negative(ratio, threshold):
    floor = summary_floor_tokens(RatioEngine(ratio, threshold))
    assert isinstance(floor, int) and floor >= 0
    if not (math.isfinite(ratio) and math.isfinite(threshold)):
        assert floor == 0


@_EXAMPLES
@given(threshold=st.integers(0, 2_000_000), ratio=st.floats(0.0, 1.0, allow_nan=False))
def test_numeric_ratio_keeps_the_compressor_arithmetic(threshold, ratio):
    assert summary_floor_tokens(RatioEngine(ratio, threshold)) == int(threshold * ratio)


def test_builtin_compressor_floor_is_threshold_times_ratio():
    cc = ContextCompressor(model="gpt-5.6-sol", threshold_percent=0.5, config_context_length=200_000, quiet_mode=True)
    assert summary_floor_tokens(cc) == int(cc.threshold_tokens * cc.summary_target_ratio) > 0
    admission = idle_compaction_admission(_idle_agent(cc), _MESSAGES, "sys", 4_000.0)
    assert admission is None or admission.floor_tokens == int(cc.threshold_tokens * cc.summary_target_ratio)


def test_hosted_engine_without_a_ratio_has_no_floor(tmp_path):
    proxy = _hosted(PluginEngine(), tmp_path)
    assert summary_floor_tokens(proxy) == 0
    assert idle_compaction_admission(_idle_agent(proxy), _MESSAGES, "sys", 4_000.0) is not None


def test_cache_edge_growth_guard_runs_on_a_plugin_engine():
    agent = SimpleNamespace(context_compressor=PluginEngine(), session_id="s", _session_db=None)
    assert isinstance(_grew_enough(agent), bool)


# --- #103410: live config reaches a plugin engine only through the contract -----------------------------------


class ContractEngine(PluginEngine):
    """A plugin engine on the contract's own ``update_model`` (per-model thresholds, window x percent)."""

    def __init__(self, window: int = 100_000) -> None:
        super().__init__(context_length=0, threshold_tokens=0)
        self.threshold_percent = 0.75
        self.update_calls = 0
        self.update_model("m", window, provider="p")

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        self.update_calls += 1
        ContextEngine.update_model(self, model, context_length, base_url, api_key, provider, api_mode)


_CFG_VALUES = st.one_of(st.none(), st.booleans(), st.integers(-10, 500_000), st.floats(), st.text(max_size=6),
                        st.dictionaries(st.sampled_from(["m", "x"]), st.one_of(st.floats(0.1, 0.9), st.text(max_size=2)),
                                        max_size=2))
_COMPRESSION = st.dictionaries(
    st.sampled_from(["enabled", "threshold", "threshold_tokens", "target_ratio", "tail_mode", "protect_last_n",
                     "protect_first_n", "proactive_prune_tokens", "idle_compact_after_seconds", "model_thresholds"]),
    _CFG_VALUES, max_size=8,
)


def _tui_agent(engine: Any) -> SimpleNamespace:
    # base_url mirrors a real agent: the shared configured_context_length_for_runtime reads it directly.
    return SimpleNamespace(model="m", provider="p", base_url="", context_compressor=engine, compression_enabled=True,
                           compression_idle_compact_after_seconds=0)


def _cfg(compression: dict[str, Any] | None = None, context_length: int | None = None) -> dict[str, Any]:
    model: dict[str, Any] = {"default": "m", "provider": "p"}
    if context_length is not None:
        model["context_length"] = context_length
    return {"model": model, "compression": compression or {}}


def _cfg_with_provider_pin(base_url: str, context_length: int) -> dict[str, Any]:
    """``_cfg`` plus a route-matching custom provider that pins the ceiling for model ``m``."""
    cfg = _cfg()
    cfg["custom_providers"] = [{"name": "local", "base_url": base_url,
                                "models": {"m": {"context_length": context_length}}}]
    return cfg


def _idle_seconds(compression: dict[str, Any]) -> int | None:
    """``None``: not a finite number of seconds, so the previous value stays."""
    try:
        return max(0, int(compression.get("idle_compact_after_seconds", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        return None


def _thresholds(compression: dict[str, Any]) -> dict[str, float]:
    raw = compression.get("model_thresholds")
    return {str(k): float(v) for k, v in raw.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)} if isinstance(raw, dict) else {}


@_EXAMPLES
@given(compression=_COMPRESSION)
def test_live_compression_config_writes_only_model_thresholds_to_a_plugin_engine(compression):
    engine = PluginEngine()
    before = dict(vars(engine))
    agent = _tui_agent(engine)

    _apply_live_compression_config(agent, {"compression": compression})

    expected_thresholds = _thresholds(compression)
    after = dict(vars(engine))
    assert after.pop("model_thresholds", {}) == expected_thresholds
    assert after == before  # no compressor knob, no private pin
    assert agent.compression_enabled is (str(compression.get("enabled", True)).lower() in {"true", "1", "yes"})
    expected = _idle_seconds(compression)
    assert agent.compression_idle_compact_after_seconds == (0 if expected is None else expected)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), "inf"])
def test_non_finite_idle_seconds_keep_the_previous_value(value):
    agent = _tui_agent(PluginEngine())
    agent.compression_idle_compact_after_seconds = 600
    _apply_live_compression_config(agent, {"compression": {"idle_compact_after_seconds": value}})
    assert agent.compression_idle_compact_after_seconds == 600


def test_non_finite_compressor_counts_do_not_abort_the_builtin_reload():
    cc = ContextCompressor(model="gpt-5.6-sol", threshold_percent=0.85, config_context_length=272_000, quiet_mode=True)
    before = cc.protect_last_n
    _apply_live_compression_config(_tui_agent(cc), {"compression": {"protect_last_n": float("inf"), "target_ratio": 0.3}})
    assert cc.protect_last_n == before
    assert math.isclose(cc.summary_target_ratio, 0.3)


def test_compression_only_edit_does_not_call_update_model():
    engine = ContractEngine()
    calls = engine.update_calls
    _apply_live_compression_config(_tui_agent(engine), _cfg({"threshold_tokens": 50_000, "tail_mode": "legacy"}))
    assert engine.update_calls == calls
    assert (engine.context_length, engine.threshold_tokens) == (100_000, 75_000)


@pytest.mark.parametrize("hosted", [False, True])
def test_live_context_length_pin_moves_the_plugin_window_and_removal_restores_it(tmp_path, hosted):
    plugin = ContractEngine(200_000)
    engine = _hosted(plugin, tmp_path) if hosted else plugin
    agent = _tui_agent(engine)
    agent.base_url = _LOCAL_ROUTE
    cfg = _cfg_with_provider_pin(agent.base_url, 128_000)
    cfg["model"]["context_length"] = 100_000
    _apply_live_compression_config(agent, cfg)
    assert agent._config_context_length == 100_000
    assert (plugin.context_length, plugin.threshold_tokens) == (100_000, 75_000)
    assert agent_compaction_session(agent).policy.context_length == 100_000
    assert "_config_context_length" not in vars(plugin)  # the pin is the agent's alone

    del cfg["model"]["context_length"]
    _apply_live_compression_config(agent, cfg)
    # The provider's context_length pins the agent exactly like construction (agent_init provider fallback),
    # so removal of the top-level key keeps the provider-derived ceiling instead of clearing it.
    assert agent._config_context_length == 128_000
    assert (plugin.context_length, plugin.threshold_tokens) == (128_000, 96_000)
    assert "_config_context_length" not in vars(plugin)


def test_fallback_session_never_gets_the_primary_s_pin():
    engine = ContractEngine(64_000)
    agent = _tui_agent(engine)
    agent.model, agent.base_url, agent._config_context_length = "backup", "", None
    agent._fallback_activated, agent._primary_runtime = True, {"model": "m", "provider": "p"}

    _apply_live_compression_config(agent, _cfg(context_length=100_000))

    assert agent._primary_runtime["config_context_length"] == 100_000
    assert agent._config_context_length is None
    assert engine.context_length == 64_000


def test_live_model_thresholds_reach_the_plugin_and_survive_a_switch():
    engine = ContractEngine()
    agent = _tui_agent(engine)
    _apply_live_compression_config(agent, _cfg({"model_thresholds": {"m": 0.5}}))
    assert engine.threshold_tokens == 50_000

    _apply_live_compression_config(agent, _cfg({"model_thresholds": {"m": 0.65}}))
    assert engine.threshold_tokens == 65_000
    engine.update_model("x", 100_000, provider="p")
    engine.update_model("m", 100_000, provider="p")
    assert engine.threshold_tokens == 65_000

    _apply_live_compression_config(agent, _cfg({}))  # removed: the configured percent again
    assert engine.model_thresholds == {}
    assert engine.threshold_tokens == 75_000 == ContractEngine().threshold_tokens


def test_live_model_thresholds_reach_a_hosted_plugin(tmp_path):
    plugin = ContractEngine()
    agent = _tui_agent(_hosted(plugin, tmp_path))
    _apply_live_compression_config(agent, _cfg({"model_thresholds": {"m": 0.6}}))
    assert plugin.model_thresholds == {"m": 0.6}
    assert plugin.threshold_tokens == 60_000


def test_live_config_sync_logs_no_warning_on_a_plugin_engine(monkeypatch, caplog):
    engine = PluginEngine()
    session = {"agent": _tui_agent(engine), "session_key": "s-103410"}
    monkeypatch.setattr(server, "_load_cfg", lambda: {"compression": {"threshold_tokens": 100_000,
                                                                      "idle_compact_after_seconds": 900}})
    with caplog.at_level(logging.WARNING):
        cast(Any, server)._sync_agent_compression_with_config("sid-103410", session)
    assert not [r for r in caplog.records if "live compression config" in r.getMessage()]
    assert session["agent"].compression_idle_compact_after_seconds == 900
    assert engine.threshold_tokens == 150_000


def test_live_config_still_reconfigures_the_builtin_compressor():
    cc = ContextCompressor(model="gpt-5.6-sol", threshold_percent=0.85, config_context_length=272_000, quiet_mode=True)
    agent = _tui_agent(cc)
    _apply_live_compression_config(agent, {"compression": {"threshold_tokens": 100_000, "target_ratio": 0.3,
                                                           "model_thresholds": {"gpt-5.6": 0.5}}})
    assert math.isclose(cc.summary_target_ratio, 0.3)
    assert cc.model_thresholds == {"gpt-5.6": 0.5}
    assert cc.threshold_tokens <= 100_000


@pytest.mark.parametrize("hosted", [False, True])
def test_live_compressor_knobs_never_reach_the_plugin(tmp_path, hosted):
    plugin = PluginEngine()
    before = dict(vars(plugin))
    engine = _hosted(plugin, tmp_path) if hosted else plugin
    _apply_live_compression_config(_tui_agent(engine), {"compression": {"threshold_tokens": 50_000, "tail_mode": "legacy"}})
    assert vars(plugin) == before


# --- #103410: the failed-apply latch retries instead of latching for the session ---------------------------


class ThrowingHookEngine(ContractEngine):
    """A contract engine whose ``update_model`` throws once, then works (a flaky plugin hook)."""

    fail_next_update_model = False  # read by the base ctor's own update_model call

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        if self.fail_next_update_model:
            self.fail_next_update_model = False
            raise RuntimeError("plugin hook boom")
        return super().update_model(model, context_length, base_url, api_key, provider, api_mode)


def test_throwing_threshold_hook_retries_next_turn_and_restores_the_threshold(monkeypatch, caplog):
    """A threshold-only edit whose hook throws must be retried on the next unchanged turn, and the
    effective threshold restored — a success-only latch would see matching thresholds and skip the hook."""
    engine = ThrowingHookEngine()
    engine.fail_next_update_model = True
    agent = _tui_agent(engine)
    session = {"agent": agent, "session_key": "s-hook-retry"}
    cfg = _cfg({"model_thresholds": {"m": 0.65}})
    monkeypatch.setattr(server, "_load_cfg", lambda: cfg)

    with caplog.at_level(logging.WARNING):
        cast(Any, server)._sync_agent_compression_with_config("sid", session)
    assert session.get("config_compression_seen") is None  # not latched
    assert engine.threshold_tokens == 75_000  # the hook never ran its recalculation (ctor default)
    assert engine.model_thresholds == {"m": 0.65}  # written before the hook, as in _sync_plugin_engine_live_config
    assert any("Could not apply live compression config" in r.getMessage() for r in caplog.records)

    # Same config, next turn: the pending flag re-calls the hook, the threshold is restored and the
    # consumed flag lets the recovery turn latch.
    caplog.clear()
    cast(Any, server)._sync_agent_compression_with_config("sid", session)
    assert engine.threshold_tokens == 65_000  # 0.65 * 100_000
    assert engine.update_calls == 2  # ctor call + the forced recovery re-call
    assert session.get("config_compression_seen") is not None


def test_throwing_custom_provider_resolver_keeps_the_pin_and_retries(monkeypatch, caplog):
    """A throwing custom-provider resolver must keep the last known-good pin, warn, and not latch — the
    next turn retries the resolution instead of stranding the stale ceiling."""
    engine = ContractEngine(64_000)
    agent = _tui_agent(engine)
    agent.base_url = _LOCAL_ROUTE
    agent._config_context_length = 256_000  # last known-good pin, distinct from the cfg's 512_000
    cfg = _cfg_with_provider_pin(agent.base_url, 512_000)
    session = {"agent": agent, "session_key": "s-resolver"}
    monkeypatch.setattr(server, "_load_cfg", lambda: cfg)

    real_resolver = hc.get_custom_provider_context_length
    calls = {"remaining": 1}

    def _flaky(*args, **kwargs):
        if calls["remaining"]:
            calls["remaining"] -= 1
            raise RuntimeError("resolver down")
        return real_resolver(*args, **kwargs)

    monkeypatch.setattr(hc, "get_custom_provider_context_length", _flaky)
    with caplog.at_level(logging.WARNING):
        cast(Any, server)._sync_agent_compression_with_config("sid", session)
    assert agent._config_context_length == 256_000  # kept, not re-resolved
    assert session.get("config_compression_seen") is None  # not latched
    assert any("Could not re-read custom_providers context_length" in r.getMessage() for r in caplog.records)

    # Next turn with the resolver healthy: the pin is re-resolved to the cfg value and the sync latches.
    caplog.clear()
    cast(Any, server)._sync_agent_compression_with_config("sid", session)
    assert agent._config_context_length == 512_000
    assert session.get("config_compression_seen") is not None


def test_external_engine_retains_custom_provider_context_pin():
    """No top-level ``model.context_length``, but a custom provider pins the ceiling: the live sync keeps
    that agent pin, exactly as construction does (agent_init provider fallback)."""
    engine = ContractEngine(120_000)
    agent = _tui_agent(engine)
    agent.base_url = _LOCAL_ROUTE
    cfg = _cfg_with_provider_pin(agent.base_url, 512_000)

    _apply_live_compression_config(agent, cfg)

    assert agent._config_context_length == 512_000
    assert (engine.context_length, engine.threshold_tokens) == (512_000, 384_000)  # 0.75 * 512_000
    assert "_config_context_length" not in vars(engine)


def test_provider_only_edit_changes_the_config_signature():
    """A provider-only edit moves the live-sync signature, so a change that can re-derive the pin triggers
    the sync instead of being skipped (the signature excludes provider entries was the gap)."""
    cfg = _cfg_with_provider_pin(_LOCAL_ROUTE, 128_000)
    before = _tui_compression_config_signature(cfg)
    cfg["custom_providers"][0]["models"]["m"]["context_length"] = 256_000
    after = _tui_compression_config_signature(cfg)
    assert before != after
