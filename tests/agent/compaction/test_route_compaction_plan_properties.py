"""Hypothesis properties for ``agent.compaction.route_plan`` and the consumers that read it (no mocks).

The resolver is pure and keeps ``0 < target <= threshold <= window``; its strategy matches an
independent decision table; a confirmed window carries every non-budget fact over and moves the
trigger only in the window's direction, agreeing with ``CompactionSession.on_overflow``. Preflight,
the startup banner, the feasibility probe and the native/prepared modes read the same trigger and
strategy as ``route_plan_for_agent`` for real agents: the built-in ``ContextCompressor`` and a plugin
engine that reports a trigger above its own window.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction import route_plan as rp
from agent.compaction._feasibility import aux_window_below_trigger, check_compression_model_feasibility
from agent.compaction.modes.native import (
    native_compaction_context_management, native_compaction_enabled, resolve_compact_threshold,
)
from agent.compaction.modes.prepared import PREPARE_BAND_RATIO, PreparedCompaction
from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import CompactionSession
from agent.compaction.turn.preflight_flow import _codex_native_auto_compaction, run_preflight_gate
from agent.compaction.ui.display import compaction_banner
from agent.compaction.context_compressor import ContextCompressor
from agent.context_engine.contract import ContextEngine

REPO = Path(__file__).resolve().parents[3]

_windows = st.integers(min_value=1_024, max_value=4_000_000)
_api_modes = st.sampled_from(["chat_completions", "codex_responses", "codex_app_server", "anthropic_messages", ""])
_app_server_modes = st.sampled_from(["native", "hermes", "off", "OFF", "Hermes", "bogus", None, ""])
_native_modes = st.sampled_from([True, False, "auto"])


@st.composite
def _configs(draw: Any) -> dict[str, Any]:
    """``compression`` / ``model`` / ``agent`` sections as config.yaml can carry them, odd values included."""
    section: dict[str, Any] = {}
    if draw(st.booleans()):
        section["enabled"] = draw(st.sampled_from([True, False, "true", "false", "maybe"]))
    if draw(st.booleans()):
        section["threshold"] = draw(st.one_of(st.floats(0.0, 1.2, allow_nan=False), st.sampled_from(["0.6", "x"])))
    if draw(st.booleans()):
        section["threshold_tokens"] = draw(st.one_of(st.integers(-5, 3_000_000), st.none()))
    for key in ("protect_first_n", "protect_last_n"):
        if draw(st.booleans()):
            section[key] = draw(st.integers(-3, 60))
    if draw(st.booleans()):
        section["abort_on_summary_failure"] = draw(st.booleans())
    cfg: dict[str, Any] = {"compression": section}
    if draw(st.booleans()):
        cfg["model"] = {"context_length": draw(st.one_of(_windows, st.integers(-10, 0)))}
    if draw(st.booleans()):
        cfg["agent"] = {"max_tokens": draw(st.integers(0, 300_000))}
    return cfg


@st.composite
def _policies(draw: Any) -> CompactionPolicy:
    return CompactionPolicy.from_config(draw(_configs()), draw(st.one_of(st.none(), _windows)))


@st.composite
def _raw_policies(draw: Any) -> CompactionPolicy:
    """Any policy an engine can report, a trigger above its own window or a zero window included."""
    window = draw(st.one_of(st.just(0), _windows))
    return CompactionPolicy(
        enabled=draw(st.booleans()), context_length=window, threshold=draw(st.integers(0, 6_000_000)),
        tail_budget=draw(st.integers(0, 50_000)), protect_first_n=draw(st.integers(0, 10)),
        protect_last_n=draw(st.integers(1, 40)), max_attempts=3, abort_on_failure=draw(st.booleans()),
        input_window=draw(st.integers(0, 6_000_000)),
    )


@st.composite
def _route_facts(draw: Any) -> dict[str, Any]:
    return {
        "compression_enabled": draw(st.booleans()),
        "api_mode": draw(_api_modes),
        "codex_app_server_auto": draw(_app_server_modes),
        "native_requested": draw(st.booleans()),
        "checkpoint_required": draw(st.booleans()),
        "summary_model": draw(st.sampled_from([None, "", "aux-model"])),
    }


def _reference_strategy(policy: CompactionPolicy, facts: dict[str, Any]) -> str:
    """The strategy table written out independently of the resolver."""
    if not (facts["compression_enabled"] and policy.enabled):
        return "disabled"
    mode = str(facts["codex_app_server_auto"] or "native").strip().lower()
    if facts["api_mode"] == "codex_app_server" and mode in ("native", "off", "bogus", ""):
        return "native_codex"
    if facts["native_requested"] and not facts["checkpoint_required"]:
        return "native_api"
    return "local"


@given(policy=st.one_of(_policies(), _raw_policies()), facts=_route_facts())
def test_resolver_is_pure_and_deterministic(policy: CompactionPolicy, facts: dict[str, Any]) -> None:
    first = rp.resolve_route_compaction_plan(policy, **facts)
    again = rp.resolve_route_compaction_plan(policy, **dict(facts))
    assert first == again and hash(first) == hash(again)
    assert first.strategy in rp.STRATEGIES


@given(policy=st.one_of(_policies(), _raw_policies()), facts=_route_facts())
def test_budgets_stay_inside_the_window(policy: CompactionPolicy, facts: dict[str, Any]) -> None:
    plan = rp.resolve_route_compaction_plan(policy, **facts)
    assert plan.context_window == max(0, policy.context_length)
    if plan.strategy != "disabled" and plan.context_window > 0 and policy.threshold > 0:
        assert 0 < plan.target_tokens <= plan.threshold_tokens <= plan.context_window
    if plan.context_window > 0:
        assert plan.threshold_tokens <= plan.context_window and plan.input_window <= plan.context_window
    # The resolver reads the policy's trigger; it only caps one the window cannot reach, and an engine
    # that sets none (0) keeps none: inventing a trigger of 1 would fire native compaction at its floor.
    if policy.threshold <= policy.context_length or policy.context_length <= 0:
        assert plan.threshold_tokens == policy.threshold
    if policy.threshold == 0:
        assert plan.threshold_tokens == 0 and plan.target_tokens == 0


@given(policy=st.one_of(_policies(), _raw_policies()), facts=_route_facts())
def test_strategy_and_mode_flags_match_the_decision_table(policy: CompactionPolicy, facts: dict[str, Any]) -> None:
    plan = rp.resolve_route_compaction_plan(policy, **facts)
    assert plan.strategy == _reference_strategy(policy, facts)
    enabled = plan.strategy != "disabled"
    assert plan.prepared_enabled == (enabled and facts["api_mode"] != "codex_app_server" and not facts["native_requested"])
    assert plan.fallback_allowed == (plan.strategy in ("local", "native_api") and not policy.abort_on_failure)
    assert plan.compacts_locally == (plan.strategy in ("local", "native_api"))
    assert plan.summary_model == (facts["summary_model"] or None)
    if plan.prepared_enabled:
        assert plan.strategy == "local"


@given(policy=_policies(), shrink=st.floats(0.05, 0.99), facts=_route_facts())
def test_a_confirmed_smaller_window_reaches_the_plan_through_the_session_clamp(
        policy: CompactionPolicy, shrink: float, facts: dict[str, Any]) -> None:
    """The one live path for a provider-stated window: ``CompactionSession.on_overflow`` clamps the policy and
    the plan is resolved from it. Route facts carry over and the trigger only moves down with the window."""
    stated = max(1_024, int(policy.context_length * shrink))
    clamped, _ = CompactionSession(policy).on_overflow(
        f"This model's maximum context length is {stated} tokens.", policy.context_length,
        now_monotonic=time.monotonic(), now_wall=time.time(),
    )
    before = rp.resolve_route_compaction_plan(policy, **facts)
    after = rp.resolve_route_compaction_plan(clamped, **facts)
    for name in ("strategy", "protect_first_n", "protect_last_n", "prepared_enabled", "fallback_allowed",
                 "summary_model", "native_requested"):
        assert getattr(after, name) == getattr(before, name)
    assert after.context_window <= before.context_window
    assert after.threshold_tokens <= before.threshold_tokens
    if after.strategy != "disabled" and after.threshold_tokens > 0:
        assert 0 < after.target_tokens <= after.threshold_tokens <= after.context_window
    if clamped.context_length < policy.context_length:  # the session clamps with the shared budget helper
        assert (clamped.input_window, clamped.threshold) == rp.confirmed_window_budget(
            context_window=policy.context_length, input_window=policy.input_window, threshold=policy.threshold,
            confirmed=clamped.context_length)


# -- single-owner parity through the real consumers ------------------------------------------------


class _PluginEngine(ContextEngine):
    """A plugin ``ContextEngine`` as the runtime sees one: contract fields and its own trigger check."""

    def __init__(self, window: int, threshold: int) -> None:
        self.context_length = window
        self.threshold_tokens = threshold
        self.protect_first_n = 3
        self.protect_last_n = 6

    @property
    def name(self) -> str:
        return "plugin"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None, focus_topic: str | None = None,
                 force: bool = False, memory_context: str = "", **_: Any) -> list[dict[str, Any]]:
        return messages

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return self.threshold_tokens > 0 and (prompt_tokens or 0) >= self.threshold_tokens


class _ReadOnlyTriggerEngine(_PluginEngine):
    """An engine whose trigger is a computed property: the plan cannot lower it and must not raise."""

    def __init__(self, window: int, threshold: int) -> None:
        super().__init__(window, 0)
        self._fixed = threshold

    @property  # type: ignore[override]
    def threshold_tokens(self) -> int:
        return self._fixed

    @threshold_tokens.setter
    def threshold_tokens(self, value: int) -> None:
        if value:
            raise AttributeError("read-only trigger")


class _BrokenEngine(_PluginEngine):
    """A plugin engine whose window and trigger reads fail (a hosted proxy whose host died), counting them."""

    def __init__(self) -> None:
        object.__setattr__(self, "reads", 0)

    def _fail(self, name: str) -> Any:
        object.__setattr__(self, "reads", self.reads + 1)
        raise RuntimeError(f"engine read failed: {name}")

    @property
    def context_length(self) -> int:  # ty: ignore[incompatible-property-override]
        return self._fail("context_length")

    @property
    def threshold_tokens(self) -> int:  # ty: ignore[incompatible-property-override]
        return self._fail("threshold_tokens")

    def __getattr__(self, name: str) -> Any:
        return self._fail(name)


_ROUTES = [("openai", "https://api.openai.com/v1"), ("openai-codex", "https://chatgpt.com/backend-api/codex"),
           ("openai", "https://chatgpt.com/backend-api/codex"), ("openrouter", "https://openrouter.ai/api/v1")]


@st.composite
def _agents(draw: Any, *, kinds: tuple[str, ...] = ("builtin", "plugin", "plugin_over_window", "plugin_unset"),
            enabled: st.SearchStrategy[bool] = st.booleans(),
            rejected: st.SearchStrategy[bool] = st.booleans()) -> SimpleNamespace:
    window = draw(st.integers(min_value=65_536, max_value=2_000_000))
    kind = draw(st.sampled_from(kinds))
    if kind == "builtin":
        engine: Any = ContextCompressor(
            "test-model", config_context_length=window, quiet_mode=True,
            threshold_percent=draw(st.floats(0.05, 0.95)), max_tokens=draw(st.sampled_from([None, 4_096, 32_000])),
        )
    elif kind == "plugin":
        engine = _PluginEngine(window, draw(st.integers(1, window)))
    elif kind == "plugin_unset":  # leaves the contract default: it makes its own compression decision
        engine = _PluginEngine(window, 0)
    else:  # reports a trigger above its own window: the plan clamps it, every consumer must agree
        engine = _PluginEngine(window, window + draw(st.integers(1, 2 * window)))
    provider, base_url = draw(st.sampled_from(_ROUTES))
    return SimpleNamespace(
        context_compressor=engine,
        compression_enabled=draw(enabled),
        api_mode=draw(_api_modes),
        codex_app_server_auto_compaction=draw(_app_server_modes),
        codex_responses_native_compaction=draw(_native_modes),
        codex_responses_compact_threshold=draw(st.sampled_from([None, 50_000, 900_000])),
        _native_compaction_rejected=draw(rejected),
        compression_checkpoint_required=draw(st.booleans()),
        provider=provider,
        base_url=base_url,
        model="gpt-5.6",
        runtime_capabilities=None,
        capabilities={},
        quiet_mode=True,
        session_id="s1",
        _deferred_prepared_pass=None,
        platform="cli",
        _delegate_depth=0,
        _persist_disabled=False,
    )


@settings(max_examples=100, deadline=None)
@given(agent=_agents(), above=st.booleans())
def test_preflight_gate_compares_against_the_plan_trigger(agent: SimpleNamespace, above: bool) -> None:
    plan = rp.route_plan_for_agent(agent)
    pressure = plan.threshold_tokens + (5 if above else -5)
    verdict = run_preflight_gate(
        agent, request_pressure_tokens=pressure, _moa_prepared_request=None, pending_moa_prepared_request=None,
        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}], system_message=None,
        user_message="hi", active_system_prompt="", conversation_history=[], api_call_count=1,
        compression_attempts=0, max_compression_attempts=0, effective_task_id="t", final_response=None,
        failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False, _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=pressure, turn_compaction_guard=None,
    )
    # No progress since the last pass: further preflight passes stop exactly at the plan's trigger.
    assert verdict._preflight_compression_blocked is (pressure >= plan.threshold_tokens)
    if plan.strategy != "disabled":
        assert _codex_native_auto_compaction(agent) is (plan.strategy == "native_codex")


@settings(max_examples=100, deadline=None)
@given(agent=_agents())
def test_banner_shows_the_plan_window_trigger_and_strategy(agent: SimpleNamespace) -> None:
    plan = rp.route_plan_for_agent(agent)
    banner = compaction_banner(agent)
    assert f"{plan.context_window:,} tokens" in banner
    assert ("auto-compression disabled" in banner) is (plan.strategy == "disabled")
    if plan.strategy != "disabled":
        assert f"= {plan.threshold_tokens:,}" in banner


@settings(max_examples=100, deadline=None)
@given(agent=_agents(), delta=st.integers(-50_000, 50_000))
def test_feasibility_clamps_against_the_plan_trigger(agent: SimpleNamespace, delta: int) -> None:
    plan = rp.route_plan_for_agent(agent)
    aux_context = max(1, plan.threshold_tokens + delta)
    assert aux_window_below_trigger(agent, aux_context) is (
        plan.strategy != "disabled" and aux_context < plan.threshold_tokens)


@settings(max_examples=100, deadline=None)
@given(agent=_agents(kinds=("builtin", "plugin_over_window"), enabled=st.just(True), rejected=st.just(False)))
def test_native_payload_follows_the_plan(agent: SimpleNamespace) -> None:
    plan = rp.route_plan_for_agent(agent)
    payload = native_compaction_context_management(agent, is_codex_backend=agent.provider == "openai-codex")
    if plan.strategy != "native_api":
        assert payload is None
        return
    # Eligible by the plan; the request still needs a wire route that accepts context_management.
    direct_api = agent.provider == "openai" and agent.base_url == "https://api.openai.com/v1"
    official_codex = agent.provider == "openai-codex" and agent.base_url.startswith("https://chatgpt.com/")
    if not (direct_api or official_codex):
        assert payload is None
        return
    [entry] = payload
    if official_codex and not agent.codex_responses_compact_threshold and 0 < plan.threshold_tokens < plan.context_window:
        # Hermes requests the checkpoint at its own trigger; the server's trigger is only the net above it.
        assert plan.threshold_tokens <= entry["compact_threshold"] < plan.context_window
        return
    assert entry == {"type": "compaction", "compact_threshold": resolve_compact_threshold(
        agent.codex_responses_compact_threshold, plan.threshold_tokens)}


def test_native_auto_follows_the_bound_engine_across_route_changes(caplog, monkeypatch) -> None:
    monkeypatch.setattr("agent.compaction.modes.native._plugin_suppression_logged", False, raising=False)
    stock = ContextCompressor("gpt-5.6", config_context_length=200_000, threshold_percent=0.75, quiet_mode=True)
    codex = ("openai-codex", "https://chatgpt.com/backend-api/codex", "gpt-5.6", "codex_responses")
    other = ("other", "https://example.invalid/v1", "other-model", "chat_completions")
    for engine in (stock, _PluginEngine(200_000, 150_000), _PluginEngine(200_000, 150_000)):
        agent = SimpleNamespace(
            context_compressor=engine, compression_enabled=True, codex_responses_native_compaction="auto",
            codex_responses_compact_threshold=None, _native_compaction_rejected=False,
            runtime_capabilities=None, capabilities={},
        )
        for route in (codex, other, codex):
            agent.provider, agent.base_url, agent.model, agent.api_mode = route
            expected = route == codex and engine is stock
            plan = rp.route_plan_for_agent(agent)
            assert plan.strategy == ("native_api" if expected else "local")
            assert plan.native_requested is native_compaction_enabled(agent) is expected
            payload = native_compaction_context_management(agent, is_codex_backend=route == codex)
            if expected:
                assert json.dumps(payload, separators=(",", ":")) == '[{"type":"compaction","compact_threshold":175000}]'
            else:
                assert payload is None
        warnings = [r for r in caplog.records if "plugin context engine" in r.getMessage()]
        assert len(warnings) == (0 if engine is stock else 1)  # once across rebuilt agents

        agent.provider, agent.base_url = "openai", "https://api.openai.com/v1"
        assert native_compaction_context_management(agent, is_codex_backend=False) is None
        agent.codex_responses_native_compaction = True
        assert native_compaction_context_management(agent, is_codex_backend=False) == [
            {"type": "compaction", "compact_threshold": 141_808}]


@settings(max_examples=100, deadline=None)
@given(agent=_agents(kinds=("builtin",), enabled=st.just(True)),
       fraction=st.one_of(st.sampled_from([0.0, 0.5, 0.87, 0.9, 1.0, 1.1]), st.floats(0.0, 1.2)))
def test_prepared_pass_eligibility_and_band_follow_the_plan(agent: SimpleNamespace, fraction: float) -> None:
    compressor = agent.context_compressor  # prepared passes exist only on the built-in compressor
    plan = rp.route_plan_for_agent(agent)
    compressor.last_prompt_tokens = int(plan.threshold_tokens * fraction)
    blocked = PreparedCompaction()._blocked(agent, compressor, "tool-batch")
    if not plan.prepared_enabled:
        assert blocked
        return
    band_floor = int(plan.threshold_tokens * (1 - PREPARE_BAND_RATIO))
    assert blocked is (compressor.last_prompt_tokens <= 0 or compressor.last_prompt_tokens < band_floor)


@settings(max_examples=100, deadline=None)
@given(agent=_agents(kinds=("plugin_over_window",), enabled=st.just(True)), data=st.data())
def test_an_over_window_plugin_trigger_is_adopted_so_the_engine_fires_at_the_plan_trigger(
        agent: SimpleNamespace, data: st.DataObject) -> None:
    engine = agent.context_compressor
    own = engine.threshold_tokens
    plan = rp.route_plan_for_agent(agent)
    assert plan.threshold_tokens == plan.context_window < own
    # Every gate resolves the plan before it asks the engine: the engine now decides at the same trigger.
    assert engine.threshold_tokens == plan.threshold_tokens
    tokens = data.draw(st.integers(plan.threshold_tokens, own - 1))
    assert engine.should_compress(tokens)
    assert rp.route_plan_for_agent(agent) == plan  # adopting is idempotent


@settings(max_examples=60, deadline=None)
@given(window=st.integers(65_536, 2_000_000), extra=st.integers(1, 100_000))
def test_a_read_only_over_window_trigger_resolves_without_raising(window: int, extra: int) -> None:
    agent = SimpleNamespace(context_compressor=_ReadOnlyTriggerEngine(window, window + extra), compression_enabled=True,
                            api_mode="chat_completions", codex_responses_native_compaction=False)
    plan = rp.route_plan_for_agent(agent)
    assert plan.threshold_tokens == window and agent.context_compressor.threshold_tokens == window + extra


@settings(max_examples=60, deadline=None)
@given(agent=_agents(kinds=("plugin_unset",), enabled=st.just(True), rejected=st.just(False)),
       configured=st.sampled_from([None, 50_000, 150_000]))
def test_an_unset_plugin_trigger_stays_unset_for_native_compaction(agent: SimpleNamespace, configured: Any) -> None:
    agent.provider, agent.base_url = "openai-codex", "https://chatgpt.com/backend-api/codex"
    agent.codex_responses_native_compaction, agent.compression_checkpoint_required = True, False
    agent.api_mode, agent.codex_responses_compact_threshold = "codex_responses", configured
    plan = rp.route_plan_for_agent(agent)
    assert plan.strategy == "native_api" and plan.threshold_tokens == 0 and plan.target_tokens == 0
    assert agent.context_compressor.threshold_tokens == 0
    payload = native_compaction_context_management(agent, is_codex_backend=True)
    # No local trigger to follow: the configured threshold, else the native default, never the 1,024 floor.
    assert payload == [{"type": "compaction", "compact_threshold": configured or 200_000}]
    assert compaction_banner(agent).endswith("= 0)")


def test_disabled_feasibility_never_reads_the_engine() -> None:
    engine = _BrokenEngine()
    check_compression_model_feasibility(SimpleNamespace(context_compressor=engine, compression_enabled=False))
    assert engine.reads == 0


def test_feasibility_survives_an_engine_that_cannot_be_read() -> None:
    engine = _BrokenEngine()
    agent = SimpleNamespace(context_compressor=engine, compression_enabled=True, api_mode="chat_completions")
    assert check_compression_model_feasibility(agent) is None
    assert engine.reads > 0


@settings(max_examples=30, deadline=None)
@given(agent=_agents(kinds=("plugin_over_window",), enabled=st.just(True)))
def test_feasibility_leaves_an_over_window_plugin_firing_at_the_window(agent: SimpleNamespace) -> None:
    check_compression_model_feasibility(agent)
    engine = agent.context_compressor
    assert engine.threshold_tokens == engine.context_length
    assert engine.should_compress(engine.context_length)


def test_importing_the_plan_loads_only_the_standard_library() -> None:
    """A process updated in place imports this brand-new module beside older cached compaction modules:
    it must pull in no first-party module beyond the packages that contain it."""
    code = (
        "import sys; import agent.compaction; before = set(sys.modules); "
        "import agent.compaction.route_plan; "
        "print(sorted(m for m in set(sys.modules) - before if m.split('.')[0] in ('agent', 'hermes_cli', 'gateway', "
        "'tools', 'utils', 'hermes_agent')))"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                          check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "['agent.compaction.route_plan']"
