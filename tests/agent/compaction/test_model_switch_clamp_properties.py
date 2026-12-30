"""#176904: a provider-stated overflow clamp never outlives a model switch, and guard checks never
resolve the deferred context window.

Everything runs through the real owners: ``agent.turn_overflow._adopt_provider_context_limit`` (the
production overflow adopter), a real ``ContextCompressor`` or ``ContextEngine`` plugin engine, the
real ``CompactionSession`` and ``route_plan_for_agent``. No mocks, no patched functions, no source
reading. The deferred-lookup half is observed on ``_resolved_context_length``: it stays ``None`` until
``get_model_context_length`` runs.
"""

from __future__ import annotations

from typing import Any

from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.guard import INEFFECTIVE_BREAKER_STRIKES, Trigger
from agent.compaction.policy import CompactionPolicy
from agent.compaction.route_plan import route_plan_for_agent
from agent.compaction.session import CompactionSession
from agent.compaction.turn.runtime_bridge import agent_compaction_session
from agent.context_engine.contract import ContextEngine
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
from agent.turn_overflow import _adopt_provider_context_limit, _Recovery

_UNSTATED = ("prompt is too long", "the request exceeds the context window", "context length exceeded")
_WINDOWS = st.integers(min_value=32_000, max_value=1_000_000)


def _usable_stated(ctx: int, frac: float) -> int:
    """A smaller window a server may state that Hermes adopts: at or above the 64K minimum, unless the
    session is already below it (LM Studio pinned there on purpose)."""
    floor = 1024 if ctx < MINIMUM_CONTEXT_LENGTH else MINIMUM_CONTEXT_LENGTH
    return floor + int((ctx - 1 - floor) * frac)


class Agent:
    """The ``AIAgent`` attributes the overflow adopter and the route plan read."""

    def __init__(self, engine: Any) -> None:
        self.context_compressor = engine
        self.model, self.base_url, self.provider, self.api_mode, self.api_key = "test-model", "", "", "", ""
        self.tools = None
        self.log_prefix = ""
        self.printed: list[str] = []

    def _buffer_vprint(self, text: str, *_args: Any, **_kwargs: Any) -> None:
        self.printed.append(text)


class PluginEngine(ContextEngine):
    """A third-party engine; ``honours_update_model=False`` keeps its window on every switch."""

    def __init__(self, context_length: int, *, honours_update_model: bool) -> None:
        self.context_length = context_length
        self.threshold_tokens = int(context_length * 0.75)
        self.honours = honours_update_model

    @property
    def name(self) -> str:
        return "plugin"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0))

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None, focus_topic: str | None = None,
        force: bool = False, memory_context: str = "",
    ) -> list[dict[str, Any]]:
        return messages[-2:]

    def update_model(self, model: str, context_length: int, *args: Any, **kwargs: Any) -> None:
        if self.honours:
            self.context_length = context_length
            self.threshold_tokens = int(context_length * 0.75)


def _compressor(ctx: int | None = None) -> ContextCompressor:
    return ContextCompressor(model="test-model", config_context_length=ctx, quiet_mode=True)


def _overflow(agent: Agent, message: str, tokens: int) -> int | None:
    """One provider overflow through the production adopter; returns the window it adopted (or None)."""
    st_ = _Recovery(
        action="fallthrough", result=None, messages=[], active_system_prompt=None, conversation_history=None,
        approx_tokens=tokens, compression_attempts=0, provider_overflow_recovery_pending=False,
        is_context_length_error=True, agent=agent, api_messages=[], system_message=None,
        effective_task_id=None, api_call_count=0, max_compression_attempts=3,
    )
    return _adopt_provider_context_limit(st_, message, agent.context_compressor.context_length)


def _switch(agent: Agent, ctx: int) -> None:
    agent.context_compressor.update_model(model="test-model", context_length=ctx)


# -- half 1: the clamp never outlives a switch ----------------------------------------------------


def test_issue_repro_adopt_96k_restore_200k_unstated_overflow_keeps_200k():
    agent = Agent(_compressor(200_000))
    _ = agent_compaction_session(agent)
    assert _overflow(agent, "maximum context length is 96000 tokens", 180_000) == 96_000
    _switch(agent, 200_000)
    assert _overflow(agent, "prompt is too long", 180_000) is None
    assert agent.context_compressor.context_length == 200_000
    assert agent_compaction_session(agent).policy.context_length == 200_000


@settings(max_examples=60, deadline=None)
@given(
    first=_WINDOWS, frac=st.floats(min_value=0.05, max_value=0.95), second=_WINDOWS,
    unstated=st.sampled_from(_UNSTATED), read_between=st.booleans(),
)
def test_unstated_overflow_after_switch_never_reports_a_stale_clamp(
    first: int, frac: float, second: int, unstated: str, read_between: bool,
):
    assume(first != MINIMUM_CONTEXT_LENGTH)
    agent = Agent(_compressor(first))
    session = agent_compaction_session(agent)
    stated = _usable_stated(first, frac)
    assert _overflow(agent, f"maximum context length is {stated} tokens", first) == stated
    if read_between:
        assert agent_compaction_session(agent) is session
    _switch(agent, second)
    assert _overflow(agent, unstated, second) is None
    comp = agent.context_compressor
    assert comp.context_length == second
    # One window: the session decides at the window the route plan and the engine hold.
    assert agent_compaction_session(agent).policy.context_length == second
    assert route_plan_for_agent(agent).context_window == second


@settings(max_examples=40, deadline=None)
@given(
    ctx=_WINDOWS, frac=st.floats(min_value=0.05, max_value=0.95), honours=st.booleans(),
    unstated=st.sampled_from(_UNSTATED),
)
def test_plugin_engine_unstated_overflow_follows_the_engine_window(
    ctx: int, frac: float, honours: bool, unstated: str,
):
    assume(ctx != MINIMUM_CONTEXT_LENGTH)
    engine = PluginEngine(ctx, honours_update_model=honours)
    agent = Agent(engine)
    stated = _usable_stated(ctx, frac)
    assert _overflow(agent, f"maximum context length is {stated} tokens", ctx) == stated
    _switch(agent, ctx)  # restore (ignored by a plugin that ignores update_model)
    assert _overflow(agent, unstated, ctx) is None
    assert engine.context_length == ctx
    assert agent_compaction_session(agent).policy.context_length == ctx


@settings(max_examples=40, deadline=None)
@given(ctx=_WINDOWS, frac=st.floats(min_value=0.05, max_value=0.95))
def test_stated_clamp_is_still_adopted_and_kept_until_a_switch(ctx: int, frac: float):
    assume(ctx != MINIMUM_CONTEXT_LENGTH)
    agent = Agent(_compressor(ctx))
    stated = _usable_stated(ctx, frac)
    assert _overflow(agent, f"maximum context length is {stated} tokens", ctx) == stated
    assert agent.context_compressor.context_length == stated
    assert _overflow(agent, "prompt is too long", stated) is None  # no growth, no further shrink
    assert agent_compaction_session(agent).policy.context_length == stated
    agent.context_compressor.on_session_reset()
    assert agent_compaction_session(agent).policy.context_length == stated  # the engine still holds it


class SessionRebaseMachine(RuleBasedStateMachine):
    """A bare session against a host whose window changes at will: every read (``rebase``) lands on
    the host's policy, whatever was clamped or reset in between, and ``reset`` returns to it."""

    @initialize(ctx=_WINDOWS)
    def setup(self, ctx: int) -> None:
        self.host = CompactionPolicy.from_config(None, ctx)
        self.session = CompactionSession(self.host)

    @rule(frac=st.floats(min_value=0.01, max_value=1.5))
    def overflow(self, frac: float) -> None:
        before = self.session.policy.context_length
        stated = max(1024, int(before * frac))
        policy, _ = self.session.on_overflow(
            f"maximum context length is {stated} tokens", stated + 1, now_monotonic=0.0, now_wall=0.0,
        )
        assert policy.context_length == min(stated, before)  # a stated window clamps, never grows

    @rule(ctx=_WINDOWS)
    def switch(self, ctx: int) -> None:
        self.host = CompactionPolicy.from_config(None, ctx)

    @rule()
    def read(self) -> None:
        self.session.rebase(self.host)
        assert self.session.policy == self.host

    @rule()
    def reset(self) -> None:
        self.session.rebase(self.host)
        self.session.reset()
        assert self.session.policy == self.host

    @invariant()
    def clamp_never_above_baseline(self) -> None:
        assert self.session.policy.context_length <= self.session._initial_policy.context_length


SessionRebaseMachine.TestCase.settings = settings(max_examples=40, stateful_step_count=20, deadline=None)
TestSessionRebase = SessionRebaseMachine.TestCase


# -- half 2: guard checks stay lazy -----------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    trigger=st.sampled_from((Trigger.PRE_API, Trigger.OVERFLOW, Trigger.MANUAL, "pre_api", "overflow")),
    cooldown=st.floats(min_value=0.0, max_value=600.0), strikes=st.integers(min_value=0, max_value=3),
    ignore_cooldown=st.booleans(),
)
def test_guard_checks_never_resolve_the_deferred_window(
    trigger: Any, cooldown: float, strikes: int, ignore_cooldown: bool,
):
    comp = _compressor()
    assert comp._resolved_context_length is None
    if cooldown > 0:
        comp._record_compression_failure_cooldown(cooldown, "summary model failed")
    comp._record_ineffective_compression_verdict(strikes)
    blocked = comp._automatic_compression_blocked_locally(ignore_cooldown=ignore_cooldown)
    assert comp._resolved_context_length is None
    if ignore_cooldown and strikes >= INEFFECTIVE_BREAKER_STRIKES:
        # A provider-proven overflow spends the tripped breaker's probation probe (#175918): admitted, one strike dropped.
        assert not blocked
        assert comp._ineffective_compression_count == INEFFECTIVE_BREAKER_STRIKES - 1
    # Read after the gate check, which may have spent that probe: the verdict reflects the latches now held.
    lazy = comp.evaluate_guard(trigger=trigger, now_monotonic=1_000.0, now_wall=1_000.0)
    assert comp._resolved_context_length is None
    # Same verdict the session gives once its window is resolved (the latch check has one owner).
    tclass_overflow = trigger in (Trigger.OVERFLOW, "overflow")
    if trigger is not Trigger.MANUAL:
        session = comp.compaction_session
        assert comp._resolved_context_length is not None
        eager = session.evaluate_guard(
            Trigger.OVERFLOW if tclass_overflow else Trigger.PRE_API, now_monotonic=1_000.0, now_wall=1_000.0,
        )
        assert (lazy.allow, lazy.reason) == (eager.allow, eager.reason)
    else:
        assert lazy.allow


@settings(max_examples=40, deadline=None)
@given(cooldown=st.floats(min_value=30.0, max_value=600.0))
def test_overflow_guard_bypasses_only_the_elective_cooldown(cooldown: float):
    comp = _compressor()
    comp._record_compression_failure_cooldown(cooldown, "summary model failed")
    assert comp._automatic_compression_blocked_locally(ignore_cooldown=False)
    assert not comp._automatic_compression_blocked_locally(ignore_cooldown=True)
    assert not comp.evaluate_guard(trigger=Trigger.PRE_API).allow
    assert comp.evaluate_guard(trigger=Trigger.OVERFLOW).allow
    assert comp._resolved_context_length is None
