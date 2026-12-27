"""Generator-based Hypothesis tests for ``CompactionSession`` wired into the agent's turn paths (no mocks).

Subjects are real objects: ``ContextCompressor`` (the default engine, whose ``compaction_session``
decides every automatic admission), a small real plugin ``ContextEngine``, and a tiny host class
standing in for the ``AIAgent`` attributes the real session-boundary hooks read (``run_agent``'s
``_transition_context_engine_session`` and ``_notify_context_engine_session_end`` run unbound on it).
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from agent.compaction.guard import GuardSnapshot, Trigger
from agent.compaction.policy import stated_window
from agent.compaction.session import (
    SUMMARY_FAILURE_COOLDOWN_SECONDS,
    CompactionSession,
    EngineResult,
)
from agent.compaction.turn.runtime_bridge import agent_compaction_session, engine_policy
from agent.context_compressor import ContextCompressor
from agent.context_engine.contract import ContextEngine
from agent.model_metadata import parse_context_limit_from_error

_OVERFLOW_TEMPLATES = (
    "This model's maximum context length is {n} tokens. However, your messages resulted in more tokens.",
    "max_model_len={n}",
    "prompt is too long: 999999 tokens > {n} maximum",
    "The input exceeds the context window; the model supports up to {n} tokens",
    "context length of {n} exceeded",
)
_NOISE = (
    "Request too large for gpt in organization: Limit 30000 tokens per minute (TPM)",
    "max_tokens: 100000 > 64000, which is the maximum allowed number of output tokens",
    "exceeded output token limit of 8192",
    "Internal server error",
    "the prompt is too long",
)


class Host:
    """The ``AIAgent`` attributes the session hooks read; no compaction state lives here."""

    def __init__(self, engine: Any) -> None:
        self.context_compressor = engine
        self.session_id = "wiring"


class TailEngine(ContextEngine):
    """A minimal third-party plugin engine with its own window and trigger."""

    def __init__(self, context_length: int, threshold_tokens: int) -> None:
        self.context_length = context_length
        self.threshold_tokens = threshold_tokens

    @property
    def name(self) -> str:
        return "tail"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0))

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None, focus_topic: str | None = None,
        force: bool = False, memory_context: str = "",
    ) -> list[dict[str, Any]]:
        return messages[-2:]


class ScriptedEngine:
    """``EngineAdapter`` whose next pass does what ``mode`` says."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def count_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return sum(len(str(m.get("content", ""))) for m in messages)

    def compact(
        self, messages: list[dict[str, Any]], *, current_tokens: int, focus: str | None, force: bool,
        bypass_cooldown: bool,
    ) -> EngineResult:
        summary = [{"role": "user", "content": "s"}]
        if self.mode == "compacted":
            return EngineResult(summary)
        if self.mode == "fallback":
            return EngineResult(summary, fallback_used=True)
        if self.mode == "aborted":
            return EngineResult(messages, aborted=True)
        return EngineResult(list(messages))  # "nothing"


def _rows(n: int) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"row {i} " + "x" * 40} for i in range(n)]


def _compressor(ctx: int) -> ContextCompressor:
    return ContextCompressor(model="test-model", config_context_length=ctx, quiet_mode=True)


# -- one parser for provider-stated windows ----------------------------------------------------


@given(
    limit=st.integers(min_value=1024, max_value=10_000_000),
    template=st.sampled_from(_OVERFLOW_TEMPLATES),
)
def test_stated_window_reads_provider_windows(limit: int, template: str):
    assert stated_window(template.format(n=limit)) == limit


@given(text=st.one_of(st.sampled_from(_NOISE), st.text(max_size=120),
                      st.builds(str.format, st.sampled_from(_OVERFLOW_TEMPLATES), n=st.integers(0, 20_000_000))))
def test_model_metadata_parser_is_the_policy_parser(text: str):
    assert parse_context_limit_from_error(text) == stated_window(text)


def test_quota_figures_are_never_read_as_a_window():
    assert stated_window(_NOISE[0]) is None
    assert stated_window(_NOISE[1]) is None
    assert stated_window(_NOISE[2]) is None


# -- the default compressor's session ----------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(ctx=st.integers(min_value=16_000, max_value=1_000_000), tokens=st.integers(min_value=0, max_value=2_000_000))
def test_compressor_session_mirrors_policy_and_decides_should_compress(ctx: int, tokens: int):
    comp = _compressor(ctx)
    session = comp.compaction_session
    assert session is comp.compaction_session  # one session per compressor
    assert session.policy == comp.policy
    decision = session.before_request(tokens, now_monotonic=time.monotonic(), now_wall=time.time())
    assert decision.allow == comp.should_compress(tokens)


@settings(max_examples=40, deadline=None)
@given(ctx=st.integers(min_value=16_000, max_value=1_000_000), smaller=st.floats(min_value=0.1, max_value=0.9))
def test_model_switch_rebases_the_session_window(ctx: int, smaller: float):
    comp = _compressor(ctx)
    session = comp.compaction_session
    new_ctx = max(8_000, int(ctx * smaller))
    comp.update_model(model="test-model", context_length=new_ctx)
    assert comp.compaction_session is session
    assert session.policy.context_length == new_ctx == comp.context_length
    session.reset()
    assert session.policy == comp.policy  # the rebased window is the new baseline


class CompressorSessionMachine(RuleBasedStateMachine):
    """Random pre-API checks, stated-window overflows, failure cooldowns, strikes, and resets
    against a real ``ContextCompressor`` and the session it decides through."""

    @initialize(ctx=st.integers(min_value=32_000, max_value=1_000_000))
    def setup(self, ctx: int) -> None:
        self.comp = _compressor(ctx)
        self.window = self.comp.compaction_session.policy.context_length

    def _cooldown_active(self, now: float) -> bool:
        return self.comp._guard_snapshot().summary_failure_cooldown_until > now

    @rule(tokens=st.integers(min_value=0, max_value=2_000_000))
    def pre_api(self, tokens: int) -> None:
        now = time.monotonic()
        session = self.comp.compaction_session
        cooling = self._cooldown_active(now)
        decision = session.before_request(tokens, now_monotonic=now, now_wall=time.time())
        if tokens < session.policy.threshold:
            assert decision.reason == "below_threshold"
        elif cooling:
            assert not decision.allow
            assert decision.reason is not None and decision.reason.startswith("cooldown:")

    @rule(frac=st.floats(min_value=0.05, max_value=1.5), template=st.sampled_from(_OVERFLOW_TEMPLATES),
          tokens=st.integers(min_value=0, max_value=2_000_000))
    def overflow(self, frac: float, template: str, tokens: int) -> None:
        now = time.monotonic()
        stated = max(1024, int(self.window * frac))
        session = self.comp.compaction_session
        before = session.policy.context_length
        snap = session.guard_snapshot
        policy, decision = session.on_overflow(template.format(n=stated), tokens, now_monotonic=now, now_wall=time.time())
        assert policy.context_length <= before  # a stated window never grows the window
        assert policy.context_length == min(before, stated)
        only_cooldown = (
            snap.structural_no_op_backoff_until <= now and snap.ineffective_count < 2
        )
        if only_cooldown:
            assert decision.allow  # overflow recovery bypasses the elective cooldown
        if policy.context_length < before:  # the host adopts it, as turn_overflow does
            self.comp.update_model(model="test-model", context_length=policy.context_length)
            assert self.comp.compaction_session.policy.context_length == policy.context_length
        self.window = self.comp.compaction_session.policy.context_length

    @rule(seconds=st.floats(min_value=5.0, max_value=SUMMARY_FAILURE_COOLDOWN_SECONDS))
    def summary_failed(self, seconds: float) -> None:
        self.comp._record_compression_failure_cooldown(seconds, "summary model failed")

    @rule(count=st.integers(min_value=0, max_value=3))
    def strikes(self, count: int) -> None:
        self.comp._record_ineffective_compression_verdict(count)

    @rule()
    def session_reset(self) -> None:
        self.comp.on_session_reset()
        raw = self.comp._compaction_session
        assert raw is not None
        assert raw.guard_snapshot == GuardSnapshot()
        assert raw.compaction_count == 0 and raw.last_prompt_tokens == 0
        adopted = self.comp.compaction_session.guard_snapshot
        assert adopted.ineffective_count == 0
        assert adopted.anti_thrash_recovery_deadline == 0.0
        assert adopted.structural_no_op_backoff_until == 0.0

    @invariant()
    def window_tracks_the_compressor(self) -> None:
        assert self.comp.compaction_session.policy.context_length == self.comp.context_length

    @invariant()
    def window_never_grows(self) -> None:
        assert self.comp.compaction_session.policy.context_length <= self.window


CompressorSessionMachine.TestCase.settings = settings(
    max_examples=25, stateful_step_count=15, deadline=None, suppress_health_check=[HealthCheck.too_slow],
)
TestCompressorSession = CompressorSessionMachine.TestCase


# -- a plugin engine's agent-owned session -----------------------------------------------------


class PluginSessionMachine(RuleBasedStateMachine):
    """Random pre-API checks, overflows, compaction passes and resets through the agent-owned
    session ``session_host`` builds for a plugin engine. Clocks are explicit and only move forward."""

    @initialize(ctx=st.integers(min_value=32_000, max_value=1_000_000), ratio=st.floats(min_value=0.3, max_value=0.9))
    def setup(self, ctx: int, ratio: float) -> None:
        self.host = Host(TailEngine(ctx, int(ctx * ratio)))
        self.now = 1_000.0
        self.window = agent_compaction_session(self.host).policy.context_length

    @rule(dt=st.floats(min_value=0.0, max_value=900.0))
    def tick(self, dt: float) -> None:
        self.now += dt

    @rule(tokens=st.integers(min_value=0, max_value=2_000_000))
    def pre_api(self, tokens: int) -> None:
        session = agent_compaction_session(self.host)
        snap = session.guard_snapshot
        decision = session.before_request(tokens, now_monotonic=self.now, now_wall=self.now)
        if tokens >= session.policy.threshold and snap.summary_failure_cooldown_until > self.now:
            assert not decision.allow and decision.reason is not None and decision.reason.startswith("cooldown:")

    @rule(tokens=st.integers(min_value=0, max_value=2_000_000))
    def overflow_recheck(self, tokens: int) -> None:
        session = agent_compaction_session(self.host)
        snap = session.guard_snapshot
        decision = session.before_request(tokens, now_monotonic=self.now, now_wall=self.now, trigger=Trigger.OVERFLOW)
        if (tokens >= session.policy.threshold and snap.ineffective_count < 2
                and snap.structural_no_op_backoff_until <= self.now):
            assert decision.allow

    @rule(frac=st.floats(min_value=0.05, max_value=1.5), template=st.sampled_from(_OVERFLOW_TEMPLATES))
    def overflow(self, frac: float, template: str) -> None:
        session = agent_compaction_session(self.host)
        before = session.policy.context_length
        stated = max(1024, int(self.window * frac))
        policy, _ = session.on_overflow(template.format(n=stated), stated + 1, now_monotonic=self.now, now_wall=self.now)
        assert policy.context_length == min(before, stated)
        self.window = min(self.window, policy.context_length)

    @rule(mode=st.sampled_from(("compacted", "fallback", "aborted", "nothing")), trigger=st.sampled_from(
        (Trigger.PRE_API, Trigger.OVERFLOW, Trigger.MANUAL)))
    def compaction(self, mode: str, trigger: Trigger) -> None:
        session = agent_compaction_session(self.host)
        report = session.run(_rows(6), trigger=trigger, engine=ScriptedEngine(mode), now_monotonic=self.now,
                             now_wall=self.now)
        if mode in ("fallback", "aborted"):
            assert session.guard_snapshot.summary_failure_cooldown_until == self.now + SUMMARY_FAILURE_COOLDOWN_SECONDS
        if mode == "compacted":
            assert report.changed and session.guard_snapshot.ineffective_count == 0

    @rule(boundary=st.sampled_from(("new", "end")))
    def session_reset(self, boundary: str) -> None:
        from run_agent import AIAgent, _notify_context_engine_session_end

        session = agent_compaction_session(self.host)
        if boundary == "new":  # /new, /reset: the host's engine transition with reset_engine
            AIAgent._transition_context_engine_session(self.host, reset_engine=True)
        else:  # CLI exit, gateway expiry, id rotation
            _notify_context_engine_session_end(self.host, [])
        assert session.guard_snapshot == GuardSnapshot()
        assert session.compaction_count == 0 and session.last_prompt_tokens == 0
        assert session.policy == engine_policy(self.host.context_compressor)  # stated clamp forgotten
        self.window = session.policy.context_length

    @invariant()
    def window_never_grows(self) -> None:
        assert agent_compaction_session(self.host).policy.context_length <= self.window

    @invariant()
    def one_session_per_engine(self) -> None:
        assert agent_compaction_session(self.host) is self.host.context_compressor.compaction_session


PluginSessionMachine.TestCase.settings = settings(max_examples=40, stateful_step_count=25, deadline=None)
TestPluginSession = PluginSessionMachine.TestCase


@settings(max_examples=25, deadline=None)
@given(ctx=st.integers(min_value=16_000, max_value=1_000_000))
def test_host_with_default_compressor_uses_the_compressor_session(ctx: int):
    comp = ContextCompressor(model="test-model", config_context_length=ctx, quiet_mode=True)
    host = Host(comp)
    assert agent_compaction_session(host) is comp.compaction_session
    assert vars(host).keys() == {"context_compressor", "session_id"}  # nothing agent-owned


@given(ctx=st.integers(min_value=16_000, max_value=1_000_000), stated=st.integers(min_value=1024, max_value=2_000_000))
def test_engine_outside_the_contract_gets_a_stateless_clamp(ctx: int, stated: int):
    class Bare:  # duck-typed engine, not a ContextEngine
        context_length = ctx
        threshold_tokens = 0

    host = Host(Bare())
    policy, _ = agent_compaction_session(host).on_overflow(
        f"maximum context length is {stated} tokens", 0, now_monotonic=0.0, now_wall=0.0)
    assert policy.context_length == min(ctx, stated)
    assert agent_compaction_session(host).policy.context_length == ctx  # nothing latched


# -- lazy import isolation ---------------------------------------------------------------------


def test_package_import_and_session_never_load_heavy_engines():
    code = (
        "import sys; import agent.compaction as c; "
        "c.CompactionSession; c.CompactionPolicy; c.Trigger; c.stated_window; "
        "import agent.compaction.session; "
        "assert 'agent.context_compressor' not in sys.modules, 'context_compressor loaded'; "
        "assert 'agent.conversation_compression' not in sys.modules, 'conversation_compression loaded'; "
        "assert 'agent.compaction.turn.runtime_bridge' not in sys.modules, 'session_host loaded'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# -- #176904 regressions: stale overflow clamps & deferred context-length lookup ---------------


class _UpdatingTailEngine(TailEngine):
    """Plugin ContextEngine that honors update_model without knowing about _compaction_session."""

    def update_model(
        self, model: str, context_length: int, base_url: str = "", api_key: Any = "",
        provider: str = "", api_mode: str = "", max_tokens: int | None = None,
    ) -> None:
        self.context_length = context_length
        self.threshold_tokens = int(context_length * 0.5)


class _IgnoringTailEngine(TailEngine):
    """Plugin ContextEngine that ignores update_model and keeps its initial window."""

    def update_model(self, *args: Any, **kwargs: Any) -> None:
        pass


class _OverflowAgent:
    """Minimal agent host for driving ``turn_overflow._adopt_provider_context_limit``."""

    def __init__(self, engine: Any) -> None:
        self.context_compressor = engine
        self.model = "test-model"
        self.base_url = "https://example.invalid/v1"
        self.api_key = ""
        self.provider = "openrouter"
        self.api_mode = "chat_completions"
        self.log_prefix = ""

    def _buffer_vprint(self, _message: str) -> None:
        pass


class _OverflowState:
    def __init__(self, agent: _OverflowAgent, approx_tokens: int = 180_000) -> None:
        self.agent = agent
        self.approx_tokens = approx_tokens


def test_adopt_provider_context_limit_does_not_leak_stale_clamp():
    """An overflow clamp must not survive a model restore or an ignored update_model (#176904)."""
    from agent.turn_overflow import _adopt_provider_context_limit

    stated_96k = "This model's maximum context length is 96000 tokens."

    # 1. Default ContextCompressor: adopt 96k -> restore 200k (no session read) -> unstated overflow.
    comp = _compressor(200_000)
    st_default = _OverflowState(_OverflowAgent(comp))
    assert _adopt_provider_context_limit(st_default, stated_96k, 200_000) == 96_000
    assert comp.context_length == 96_000
    comp.update_model(model="test-model", context_length=200_000)
    assert comp._compaction_session is not None
    assert comp._compaction_session.policy.context_length == 200_000
    assert _adopt_provider_context_limit(st_default, "prompt is too long", 200_000) is None
    assert comp.context_length == 200_000

    # 2. Plugin engine honoring update_model: adopt 96k -> switch back 200k (no read) -> unstated overflow.
    honoring = _UpdatingTailEngine(200_000, 100_000)
    st_honoring = _OverflowState(_OverflowAgent(honoring))
    assert _adopt_provider_context_limit(st_honoring, stated_96k, 200_000) == 96_000
    assert honoring.context_length == 96_000
    honoring.update_model(model="test-model", context_length=200_000)
    assert _adopt_provider_context_limit(st_honoring, "prompt is too long", 200_000) is None
    assert honoring.context_length == 200_000

    # 3. Plugin engine ignoring update_model: adopt 96k (stays 200k) -> unstated overflow.
    ignoring = _IgnoringTailEngine(200_000, 100_000)
    st_ignoring = _OverflowState(_OverflowAgent(ignoring))
    assert _adopt_provider_context_limit(st_ignoring, stated_96k, 200_000) == 96_000
    assert ignoring.context_length == 200_000
    assert _adopt_provider_context_limit(st_ignoring, "prompt is too long", 200_000) is None
    assert ignoring.context_length == 200_000


def test_model_switch_unstated_overflow_does_not_poison_new_model_cache(tmp_path, monkeypatch):
    """Model A's 96k clamp must not leak into Model B's disk cache on an unstated overflow (#176904)."""
    from agent.model_metadata import get_cached_context_length
    from agent.turn_overflow import _adopt_provider_context_limit

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    model_a, model_b = "model-a-cache-test", "model-b-cache-test"
    base_url = "https://example.invalid/v1"

    for engine in (_compressor(200_000), _UpdatingTailEngine(200_000, 100_000)):
        cache_dir = tmp_path / type(engine).__name__
        monkeypatch.setenv("HERMES_HOME", str(cache_dir))

        agent = _OverflowAgent(engine)
        agent.model = model_a
        agent.base_url = base_url
        state = _OverflowState(agent)

        assert _adopt_provider_context_limit(
            state, "This model's maximum context length is 96000 tokens.", 200_000
        ) == 96_000
        assert get_cached_context_length(model_a, base_url) == 96_000
        assert get_cached_context_length(model_b, base_url) is None

        # Switch to uncached Model B at 200k without reading compaction_session in between.
        agent.model = model_b
        engine.update_model(model=model_b, context_length=200_000, base_url=base_url)

        adopted = _adopt_provider_context_limit(state, "prompt is too long", 200_000)
        assert (adopted, engine.context_length, get_cached_context_length(model_b, base_url)) == (
            None, 200_000, None,
        )

        # A subsequent explicit 144k error populates Model B's disk cache cleanly.
        adopted_explicit = _adopt_provider_context_limit(
            state, "This model's maximum context length is 144000 tokens.", 200_000
        )
        assert adopted_explicit == 144_000
        assert engine.context_length == 144_000
        assert get_cached_context_length(model_b, base_url) == 144_000


def test_guard_checks_preserve_deferred_context_length_lookup(monkeypatch):
    """evaluate_guard and _automatic_compression_blocked_locally must not resolve context_length (#176904)."""
    import agent.context_compressor as cc_mod

    calls = 0
    real_lookup = cc_mod.get_model_context_length

    def counting_lookup(*args: Any, **kwargs: Any) -> int:
        nonlocal calls
        calls += 1
        return real_lookup(*args, **kwargs)

    monkeypatch.setattr(cc_mod, "get_model_context_length", counting_lookup)

    comp = ContextCompressor(model="test-model", quiet_mode=True)
    assert calls == 0
    assert comp._resolved_context_length is None

    assert comp.evaluate_guard().allow is True
    assert comp._automatic_compression_blocked_locally() is False
    assert calls == 0
    assert comp._resolved_context_length is None

    now = time.monotonic()
    comp._summary_failure_cooldown_until = now + 120.0
    blocked = comp.evaluate_guard(trigger=Trigger.PRE_API, now_monotonic=now, now_wall=time.time())
    assert blocked.allow is False and blocked.reason is not None and blocked.reason.startswith("cooldown:")
    assert comp.evaluate_guard(trigger=Trigger.OVERFLOW, now_monotonic=now, now_wall=time.time()).allow is True
    assert comp._automatic_compression_blocked_locally() is True
    assert calls == 0
    assert comp._resolved_context_length is None
