"""The live automatic-compaction decision: ``CompactionSession`` asked once per request, with the host's facts.

``CompactionSession.before_request`` / ``on_overflow`` are the documented surface; this module is their single
implementation and the session adapter every turn site goes through:

* ``request_verdict`` / ``overflow_verdict`` / ``overflow_needs_pass``: threshold first, then the host holds in
  ``RequestFacts``, then the latches, read once (the engine's own reading when the caller hands one in, else
  the session's ``evaluate_guard``).
* ``EngineAdmission`` / ``overflow_latch_admission``: the only place a turn site asks an engine
  ``should_compress*`` or reads its latches.
* ``decision_session``, ``compaction_turn_state``, ``session_stamp``, ``compaction_config``: the session synced
  to the agent's ``compression.enabled``, the agent's ``CompactionTurnState`` and the session stamp it is keyed
  by, and the agent's compaction flags with ``CompactionConfig``'s defaults.

A brand-new leaf on purpose: a process that outlived ``hermes update`` holds older copies of ``session``,
``runtime_bridge`` and the turn modules, and loads the newer turn modules lazily on its first turn. Those reach
every new name here, never a name added to a module the old process may already hold; the functions only call
API that every older ``CompactionSession`` has. Importing it loads only the standard library.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.compaction.config import CompactionConfig
    from agent.compaction.guard import GuardDecision, Trigger
    from agent.compaction.policy import CompactionPolicy
    from agent.compaction.session import CompactionSession
    from agent.compaction.turn_state import CompactionTurnState

logger = logging.getLogger(__name__)

__all__ = [
    "ATTEMPTS_EXHAUSTED", "AWAITING_REAL_USAGE", "DEFER_TO_REAL_USAGE", "HOST_OWNS_COMPACTION", "INSUFFICIENT_PROGRESS",
    "REVIEW_FORK_PENDING", "TURN_GUARD_PAUSED", "Admission", "EngineAdmission", "RequestFacts", "compaction_config",
    "compaction_turn_state", "decision_session", "is_latch_block", "overflow_latch_admission", "overflow_needs_pass",
    "overflow_verdict", "request_verdict", "session_stamp",
]

# An engine's ``(should_compress, block_reason)`` reading, or a callable that takes it when needed.
Admission = tuple[bool, str | None] | Callable[[], tuple[bool, str | None]]

# Host holds a request verdict reports before any latch is read. None of them is a latch block, so a caller
# never warns "compression blocked" for one (``is_latch_block``).
ATTEMPTS_EXHAUSTED = "attempts_exhausted"
REVIEW_FORK_PENDING = "review_fork_pending"
INSUFFICIENT_PROGRESS = "insufficient_progress"
DEFER_TO_REAL_USAGE = "defer_to_real_usage"
AWAITING_REAL_USAGE = "awaiting_real_usage"
HOST_OWNS_COMPACTION = "host_owns_compaction"
TURN_GUARD_PAUSED = "turn_guard_paused"
_NOT_LATCHES = frozenset({
    "disabled", "below_threshold", "lock_held", "lock_held_over_window", ATTEMPTS_EXHAUSTED, REVIEW_FORK_PENDING,
    INSUFFICIENT_PROGRESS, DEFER_TO_REAL_USAGE, AWAITING_REAL_USAGE, HOST_OWNS_COMPACTION, TURN_GUARD_PAUSED,
})


def is_latch_block(decision: GuardDecision) -> bool:
    """Whether *decision* refused because a latch (cooldown, backoff, breaker, refill, unread rows) is armed: the
    one refusal a caller surfaces as "compression blocked". A host hold or a request under its threshold is not."""
    return not decision.allow and decision.reason not in _NOT_LATCHES


@dataclass(frozen=True, slots=True)
class RequestFacts:
    """What the host knows about one request beyond its size, gathered once and handed to the verdict.

    An elective request honours every field. A provider-proven overflow re-check honours only ``cooldown`` and
    ``attempts_remaining``: the provider already refused the request, so a noisy estimate, a paused turn guard or
    a progress latch cannot hold its recovery back, but a summary cooldown still defers it (running the pass
    through the cooldown would buy another summary call on a route that just failed).
    """

    attempts_remaining: int | None = None  # None: the host keeps no attempt budget for this request
    cooldown: str | None = None  # an armed summary-failure cooldown (``cooldown:<s>``) the host read
    review_fork_pending: bool = False  # the review fork's first request has not gone out yet
    preflight_blocked: bool = False  # an earlier pass this turn made insufficient progress
    defer_to_real_usage: bool = False  # a rough estimate the provider's next real count must confirm
    awaiting_real_usage: bool = False  # a fresh checkpoint must reach the provider before stale usage counts
    host_owns_compaction: bool = False  # the route compacts on its own (codex app-server native mode)
    turn_guard_paused: bool = False  # the turn's convergence guard admits sending this request as-is


_NO_FACTS = RequestFacts()


def _host_hold(facts: RequestFacts, *, overflow: bool) -> str | None:
    """The first host hold in *facts* that applies to this trigger class, or None.

    Overflow re-check: the summary cooldown first (it lapses on its own, so the caller defers rather than
    exhausts), then the attempt budget. Elective: the budget, the holds that say "not now", a noisy estimate,
    the cooldown, then the route and the turn guard (the order the warnings name them in)."""
    exhausted = facts.attempts_remaining is not None and facts.attempts_remaining <= 0
    if overflow:
        return facts.cooldown or (ATTEMPTS_EXHAUSTED if exhausted else None)
    for held, reason in (
        (exhausted, ATTEMPTS_EXHAUSTED),
        (facts.review_fork_pending, REVIEW_FORK_PENDING),
        (facts.awaiting_real_usage, AWAITING_REAL_USAGE),
        (facts.preflight_blocked, INSUFFICIENT_PROGRESS),
        (facts.defer_to_real_usage, DEFER_TO_REAL_USAGE),
        (bool(facts.cooldown), facts.cooldown),
        (facts.host_owns_compaction, HOST_OWNS_COMPACTION),
        (facts.turn_guard_paused, TURN_GUARD_PAUSED),
    ):
        if held:
            return reason
    return None


# -- the verdict ----------------------------------------------------------------------------------------------


def _verdict(
    session: CompactionSession, request_tokens: int, *, overflow: bool, post_truncation: bool, now_monotonic: float,
    now_wall: float, admission: Admission | None, facts: RequestFacts,
) -> GuardDecision:
    from agent.compaction.decision import CompactionGuard, CompactionSnapshot, evaluate_compaction_decision
    from agent.compaction.guard import GuardDecision, Trigger

    policy = session.policy
    session.last_prompt_tokens = max(0, request_tokens)
    snapshot = CompactionSnapshot(
        prompt_tokens=request_tokens, threshold_tokens=policy.threshold, context_window=policy.context_length,
        strategy="sync", prepared_enabled=False, lock_held=False, turn_fits_window=False, has_pending_prepared=False,
        is_overflow=overflow, new_messages_since_last_compaction=0,
        post_truncation_tokens=request_tokens if post_truncation else None,
    )
    if not policy.enabled:
        return GuardDecision(allow=False, reason="disabled")
    # The threshold: the session's own, except that an elective request whose engine reading is handed in is
    # measured by the engine's trigger (a plugin engine may decide by more than its ``threshold_tokens``). An
    # overflow re-check is always the session's post-truncation measure.
    if (overflow or admission is None) and evaluate_compaction_decision(snapshot, CompactionGuard()).action == "none":
        return GuardDecision(allow=False, reason="below_threshold")
    held = _host_hold(facts, overflow=overflow)
    if held is not None:
        return GuardDecision(allow=False, reason=held)
    if admission is None:
        # The session's own single reading; any probation update it carries lands on ``guard_snapshot``.
        return session.evaluate_guard(
            Trigger.OVERFLOW if overflow else Trigger.PRE_API, now_monotonic=now_monotonic, now_wall=now_wall,
        )
    allowed, reason = admission if isinstance(admission, tuple) else admission()
    if allowed:
        return GuardDecision(allow=True)
    # The engine declined with no latch named: its own trigger says the request is under its threshold.
    return GuardDecision(allow=False, reason=reason or "below_threshold")


def request_verdict(
    session: CompactionSession, request_tokens: int, *, now_monotonic: float, now_wall: float,
    trigger: Trigger | str = "pre_api", admission: Admission | None = None,
    facts: RequestFacts | None = None,
) -> GuardDecision:
    """``CompactionSession.before_request``: should this request be compacted first?

    ``compression.enabled``, the threshold, then the host holds in *facts*, then the latches for *trigger*:
    elective (``PRE_API``-class) honours every latch; the re-check after a provider overflow (``OVERFLOW``)
    measures the rebuilt request against the session's threshold (post-truncation) and bypasses the elective
    cooldown latch, never the breaker or structural backoff. *admission* is the engine's own single reading for
    this request, or a callable that takes it: called at most once, and only when nothing before it decided, so
    the engine's reading (and its side effects) happen exactly where the latches decide. When given, the session
    does not read the latches again, and an elective request is measured by the engine's own trigger (a plugin
    engine may decide by more than its ``threshold_tokens``)."""
    from agent.compaction.guard import TriggerClass, trigger_class

    overflow = trigger_class(trigger) is TriggerClass.OVERFLOW
    return _verdict(
        session, request_tokens, overflow=overflow, post_truncation=overflow, now_monotonic=now_monotonic,
        now_wall=now_wall, admission=admission, facts=facts or _NO_FACTS,
    )


def overflow_verdict(
    session: CompactionSession, error_message: str, request_tokens: int, *, now_monotonic: float, now_wall: float,
    stated_window: int | None = None, admission: Admission | None = None,
) -> tuple[CompactionPolicy, GuardDecision]:
    """``CompactionSession.on_overflow``: the provider rejected *request_tokens* as too long.

    Learn any window it states (in the error, or *stated_window* for a limit the caller knows from the error
    class, such as a subscription tier), never larger than the one the session had, then decide recovery past
    the elective cooldown with one latch reading (*admission* when the engine hands its own in).
    ``compression.enabled: false`` forbids recovery too (reason ``disabled``). The caller acts on the verdict:
    allowed recovers, a latch that lapses or may still defer defers, a fatal one ends the turn."""
    from agent.compaction.policy import stated_window as parse_stated_window
    from agent.compaction.session import _clamp_policy

    for window in (parse_stated_window(error_message), stated_window):
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            session.policy = _clamp_policy(session.policy, window)
    decision = _verdict(
        session, request_tokens, overflow=True, post_truncation=False, now_monotonic=now_monotonic,
        now_wall=now_wall, admission=admission, facts=_NO_FACTS,
    )
    return session.policy, decision


def overflow_needs_pass(session: CompactionSession, request_tokens: int) -> bool:
    """After a provider overflow, does the rebuilt request (~*request_tokens*, post-truncation) still need a
    forced pass? The threshold alone decides: no latch is read and nothing is mutated; the pass's own verdict
    reads the latches once. ``compression.enabled: false`` keeps the re-check armed (the caller fails closed)."""
    return request_tokens >= session.policy.threshold


# -- the agent's session, bookkeeping and flags ---------------------------------------------------------------


def _declared_policy(engine: Any, *, raw_trigger: bool = False) -> CompactionPolicy:
    """The policy an engine reports: ``route_plan.engine_policy`` (the built-in's snapshot, or the contract
    fields), plus the window and trigger an engine outside the contract declares on itself. Without that, an
    engine outside the contract would read as a 0-token window and the first overflow would clamp it to 0.
    ``raw_trigger``: keep a declared trigger of 0 ("always due") instead of the computed default."""
    from agent.compaction.policy import CompactionPolicy
    from agent.compaction.route_plan import engine_policy
    from agent.context_engine.contract import ContextEngine

    policy = engine_policy(engine)
    if isinstance(engine, ContextEngine):
        return policy
    try:
        fields = vars(engine)
    except TypeError:  # a slotted engine declares nothing on its instance
        return policy
    window, trigger = fields.get("context_length"), fields.get("threshold_tokens")
    if not (isinstance(window, int) and not isinstance(window, bool) and window > 0):
        return policy
    declared = CompactionPolicy.from_config(None, window)
    if isinstance(trigger, int) and not isinstance(trigger, bool) and (trigger > 0 or raw_trigger):
        declared = replace(declared, threshold=max(0, trigger))
    return declared


def decision_session(agent: Any) -> CompactionSession:
    """The ``CompactionSession`` deciding for ``agent.context_compressor``, synced to the agent's
    ``compression.enabled`` (the engine's policy cannot know the agent turned compaction off, and the session's
    ``disabled`` verdict is the one every automatic caller reads)."""
    from agent.compaction.session import CompactionSession
    from agent.context_engine.contract import ContextEngine

    from agent.compaction.route_plan import resolve_route_compaction_plan

    # The engine owns its session (latches, window); one outside the contract has nowhere to keep latches and
    # gets a one-shot session over the window and trigger it reports.
    engine = agent.context_compressor
    contract = isinstance(engine, ContextEngine)
    owned = engine.compaction_session if contract else None
    # Only a real session decides (a spec'd double answers with a mock): anything else gets a one-shot one.
    session = owned if isinstance(owned, CompactionSession) else CompactionSession(_declared_policy(engine))
    enabled = compaction_config(agent).compression_enabled
    threshold = session.policy.threshold
    # Whether the engine's class (not the contract) defines its own ``compaction_session``; walking the MRO
    # also holds for a spec'd test double whose class carries no contract attributes.
    own_session = any("compaction_session" in vars(k) for k in type(engine).__mro__ if k is not ContextEngine)
    if not contract or not own_session:
        # A plugin engine's trigger is the route plan's: ``0`` stays "always due" (the default session would
        # substitute a computed trigger) and one above the window is capped (a read-only or hosted trigger
        # cannot be lowered), so the overflow re-check never waves a rejected request through. The built-in
        # compressor and engines with their own ``compaction_session`` keep their policy.
        threshold = resolve_route_compaction_plan(_declared_policy(engine, raw_trigger=True)).threshold_tokens
    if session.policy.enabled is not enabled or session.policy.threshold != threshold:
        session.rebase(replace(session.policy, enabled=enabled, threshold=threshold))
    return session


def compaction_turn_state(agent: Any) -> CompactionTurnState:
    """The agent's ``CompactionTurnState`` (overflow-deferral streak, cooldown-resend record), created on first
    use: the single owner of that bookkeeping; nothing keeps it on loose agent attributes any more."""
    from agent.compaction.turn_state import CompactionTurnState

    state = vars(agent).get("compaction_state")
    if not isinstance(state, CompactionTurnState):
        state = CompactionTurnState()
        agent.compaction_state = state
    return state


def session_stamp(agent: Any) -> tuple[Any, int]:
    """The session *and* the session-state reset that turn bookkeeping is recorded in. The id alone is not
    enough: switching to another chat and back (``/resume``) returns to the same id, but every switch goes
    through ``reset_session_state``, which advances the epoch."""
    return agent.session_id, int(vars(agent).get("_session_reset_epoch", 0) or 0)


# The agent attributes ``agent_init`` installs from ``compression:`` that the turn decision reads.
_CONFIG_FIELDS = (
    "compression_enabled", "compression_checkpoint_required", "max_compression_attempts",
    "compression_idle_compact_after_seconds", "codex_app_server_auto_compaction",
)


def compaction_config(agent: Any) -> CompactionConfig:
    """The agent's compaction flags as a ``CompactionConfig``: each value ``agent_init`` installed, else the
    config's own default (a host built without ``agent_init``). A value the config refuses keeps its default,
    so one bad flag never takes the others with it. Read live: a config reload or a test flips the attribute."""
    from agent.compaction.config import CompactionConfig

    config = CompactionConfig()
    state = vars(agent)
    for name in _CONFIG_FIELDS:
        if name in state:
            try:
                config = config.replace(**{name: state[name]})
            except (TypeError, ValueError):
                logger.debug("compaction flag %s=%r refused; keeping the default", name, state[name])
    return config


# -- the engine's reading (the session adapter) ----------------------------------------------------------------


def _admission_pair(reading: Any) -> tuple[bool, str | None]:
    """``(should_compress, block_reason)`` from an engine's ``should_compress_info`` reading; a bare truth value (an
    engine that answers ``should_compress`` only) names no reason."""
    if isinstance(reading, tuple) and len(reading) == 2:
        allowed, reason = reading
        return bool(allowed), reason if isinstance(reason, str) and reason else None
    return bool(reading), None


class EngineAdmission:
    """The engine's single latch reading for one request, taken on first call and kept.

    The only place the turn's automatic-compaction sites ask an engine ``should_compress*``: callers hand an
    instance to the verdict, which calls it only when the latches decide. Elective: ``should_compress`` (one
    read), and the block reason only when it refused. A provider-proven overflow: the engine's reading past the
    elective cooldown (``ignore_cooldown``) where the engine supports it, keeping the reason so a lapsing latch
    is told apart from a fatal one."""

    __slots__ = ("_engine", "_overflow", "_reading", "_tokens")

    def __init__(self, engine: Any, tokens: int, *, overflow: bool) -> None:
        self._engine, self._tokens, self._overflow = engine, tokens, overflow
        self._reading: tuple[bool, str | None] | None = None

    @property
    def taken(self) -> tuple[bool, str | None] | None:
        """The reading, when the verdict asked for it; None when a hold or the threshold decided first."""
        return self._reading

    def __call__(self) -> tuple[bool, str | None]:
        if self._reading is None:
            self._reading = self._read()
        return self._reading

    def _read(self) -> tuple[bool, str | None]:
        from agent.compaction.summary import accepts_keyword_argument

        engine, tokens = self._engine, self._tokens
        # ``should_compress_info`` is optional and its signature is not guaranteed (a subclass may override it
        # without ``ignore_cooldown``): checked on its own, by signature, whatever the engine's class.
        info = getattr(engine, "should_compress_info", None)
        if self._overflow:
            if callable(info) and accepts_keyword_argument(info, "ignore_cooldown"):
                return _admission_pair(info(tokens, ignore_cooldown=True))
            if accepts_keyword_argument(engine.should_compress, "ignore_cooldown"):
                return bool(engine.should_compress(tokens, ignore_cooldown=True)), None
            return bool(engine.should_compress(tokens)), None
        if engine.should_compress(tokens):
            return True, None
        if callable(info):
            try:
                return False, _admission_pair(info(tokens))[1]
            except Exception:  # health: allow BLE001 -- a buggy plugin reason read only loses the warning text
                logger.debug("should_compress_info raised; no block reason", exc_info=True)
        return False, None


def overflow_latch_admission(engine: Any) -> Callable[[], tuple[bool, str | None]] | None:
    """The engine's own latch reading for provider-overflow recovery (past the elective cooldown), refreshed from
    its durable rows before it blocks; None for an engine that keeps no latches (the session reads its own).

    Returned as a callable the verdict takes only once nothing before the latches decided: reading can spend
    the breaker's probation probe, so a disabled agent or an engine that is not asked never loses it. A latch
    that lapsed between the two reads names no reason and admits: never a fatal block."""
    blocked = getattr(engine, "_automatic_compression_blocked", None)
    reason_of = getattr(engine, "_compression_block_reason", None)
    if not (callable(blocked) and callable(reason_of)):
        return None

    def read() -> tuple[bool, str | None]:
        if not blocked(ignore_cooldown=True):
            return True, None
        reason = reason_of(ignore_cooldown=True)
        return (False, reason) if isinstance(reason, str) and reason else (True, None)

    return read
