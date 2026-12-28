"""One session's compaction state and the single surface every compaction caller goes through.

``CompactionSession`` owns the per-session latches (``GuardSnapshot``), the parsed
``CompactionPolicy``, and the last known prompt size. Turns ask ``before_request``, provider
overflow errors go to ``on_overflow``, ``/compress`` asks ``manual_check``, and every admitted pass
runs through ``run``, which drives either the default compressor or a plugin ``ContextEngine``
behind the same ``EngineAdapter`` and folds the outcome back into the latches. ``reset`` returns
the session to a clean slate at ``/new`` or any other session boundary; ``rebase`` syncs the window
to the host's on every read (the host owns it) without touching the latches.

A host whose latches live in a durable store (the default compressor) assigns ``guard_snapshot``
from that store before asking, and persists any ``new_*`` mutation the returned decision carries.

The module is pure apart from the engine call: clocks are passed in, nothing is persisted, and
the heavy compressor modules load only when ``ContextEngineAdapter`` actually wraps one.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from agent.compaction.guard import (
    GuardDecision,
    GuardSnapshot,
    Trigger,
    TriggerClass,
    evaluate_local,
    trigger_class,
)
from agent.compaction.policy import CompactionPolicy, compute_tail_budget, stated_window
from agent.compaction.route_plan import confirmed_window_budget
# Re-exported API; in-tree callers import agent.compaction._engine_bindings directly (its docstring says why).
from agent.compaction._engine_bindings import (
    close_context_engine_session_db,
    context_engine_persistence,
    context_engine_session_db,
    finalize_context_engine_compression_notification,
)

if TYPE_CHECKING:
    from agent.compaction.decision import CompactionDecision, CompactionSnapshot
    from agent.context_engine.contract import ContextEngine

logger = logging.getLogger(__name__)

SUMMARY_FAILURE_COOLDOWN_SECONDS = 600.0  # same window the default compressor arms on a failed summary
MANUAL_MIN_MESSAGES = 4

Messages = list[dict[str, Any]]


class CompactionOutcome(StrEnum):
    """What one ``CompactionSession.run`` pass did to the transcript."""

    COMPACTED = "compacted"  # the engine shrank the rows with a real summary
    FALLBACK = "fallback"  # the rows shrank, but behind a static fallback because the summary failed
    ABORTED = "aborted"  # the engine refused or raised; rows unchanged
    GREW = "grew"  # the engine's result was larger than its input; rows unchanged
    NOTHING = "nothing"  # the engine returned rows of the same size; nothing to reclaim


@dataclass(frozen=True, slots=True)
class CompactionReport:
    """Frozen result of one ``run``. ``messages`` is what the caller should keep: the engine's rows
    for ``COMPACTED``/``FALLBACK``, the untouched input for every other outcome."""

    outcome: CompactionOutcome
    before_tokens: int
    after_tokens: int
    before_rows: int
    after_rows: int
    error: str | None = None
    messages: Messages = field(default_factory=list, compare=False, repr=False)

    @property
    def changed(self) -> bool:
        return self.outcome in (CompactionOutcome.COMPACTED, CompactionOutcome.FALLBACK)


@dataclass(frozen=True, slots=True)
class EngineResult:
    """What an engine handed back: its rows, and whether it fell back or refused."""

    messages: Messages
    fallback_used: bool = False
    aborted: bool = False


class EngineAdapter(Protocol):
    """The one shape ``CompactionSession.run`` drives, for the default engine and plugins alike."""

    def count_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int: ...

    def compact(
        self,
        messages: Messages,
        *,
        current_tokens: int,
        focus: str | None,
        force: bool,
        bypass_cooldown: bool,
    ) -> EngineResult: ...


def _rough_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    from agent.model_metadata import estimate_messages_tokens_rough

    return estimate_messages_tokens_rough([dict(m) for m in messages])


class ContextEngineAdapter:
    """``EngineAdapter`` over any ``ContextEngine``: the default ``ContextCompressor`` or a plugin.

    Only the default compressor reports fallbacks, aborts and the overflow cooldown bypass; a plugin
    engine gets the base ``compress`` contract and its outcome is read from the rows it returns.
    """

    __slots__ = ("_count", "engine")

    def __init__(
        self,
        engine: ContextEngine,
        *,
        count_tokens: Callable[[Sequence[Mapping[str, Any]]], int] | None = None,
    ) -> None:
        self.engine = engine
        self._count = count_tokens or _rough_tokens

    def count_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return self._count(messages)

    def compact(
        self,
        messages: Messages,
        *,
        current_tokens: int,
        focus: str | None,
        force: bool,
        bypass_cooldown: bool,
    ) -> EngineResult:
        from agent.compaction.context_compressor import ContextCompressor

        engine = self.engine
        if isinstance(engine, ContextCompressor):
            out = engine.compress(
                messages, current_tokens=current_tokens, focus_topic=focus, force=force,
                bypass_cooldown=bypass_cooldown,
            )
            return EngineResult(
                messages=out,
                fallback_used=engine._last_summary_fallback_used is True,
                aborted=engine._last_compress_aborted is True,
            )
        return EngineResult(
            messages=engine.compress(messages, current_tokens=current_tokens, focus_topic=focus, force=force),
        )


def _clamp_policy(policy: CompactionPolicy, stated: int) -> CompactionPolicy:
    """*policy* rebuilt over a provider-stated window smaller than the one it was parsed for."""
    if stated >= policy.context_length:
        return policy
    effective, threshold = confirmed_window_budget(
        context_window=policy.context_length, input_window=policy.input_window, threshold=policy.threshold,
        confirmed=stated,
    )
    return replace(
        policy,
        context_length=stated,
        input_window=effective,
        threshold=threshold,
        tail_budget=compute_tail_budget(stated, threshold),
    )


_DISABLED = GuardDecision(allow=False, reason="disabled")
_BELOW_THRESHOLD = GuardDecision(allow=False, reason="below_threshold")
_TOO_FEW_MESSAGES = GuardDecision(allow=False, reason="too_few_messages")
_ALLOW = GuardDecision(allow=True)


class CompactionSession:
    """Compaction state for one session; every trigger goes through these five methods."""

    __slots__ = ("_initial_policy", "compaction_count", "guard_snapshot", "in_place", "last_prompt_tokens", "policy")

    def __init__(self, policy: CompactionPolicy, *, in_place: bool = True) -> None:
        self._initial_policy = policy
        self.policy = policy
        self.in_place = in_place  # host choice: rewrite this transcript rather than rotate to a child session
        self.guard_snapshot = GuardSnapshot()
        self.last_prompt_tokens = 0
        self.compaction_count = 0

    # -- admission ---------------------------------------------------------------------------

    def evaluate_guard(self, trigger: Trigger, *, now_monotonic: float, now_wall: float) -> GuardDecision:
        """Evaluate the latches for *trigger* (no threshold): ``OVERFLOW`` skips the elective
        cooldown and rapid-refill pause, every other class honours them. Any probation or recovery
        mutation the decision carries is applied to ``guard_snapshot`` before returning."""
        decision = evaluate_local(
            self.guard_snapshot,
            now_monotonic=now_monotonic,
            now_wall=now_wall,
            ignore_cooldown=trigger_class(trigger) is TriggerClass.OVERFLOW,
        )
        snap = self.guard_snapshot
        if decision.new_recovery_deadline is not None:
            snap = replace(snap, anti_thrash_recovery_deadline=decision.new_recovery_deadline)
        if decision.new_ineffective_count is not None:
            snap = replace(snap, ineffective_count=decision.new_ineffective_count)
        self.guard_snapshot = snap
        return decision

    def evaluate(
        self, snapshot: CompactionSnapshot, *, now_monotonic: float, now_wall: float,
        admission: tuple[bool, str | None] | None = None,
    ) -> CompactionDecision:
        """The automatic-compaction verdict for *snapshot* under this session's latches and policy.

        The latches are read at most once, and only when they can change the verdict (not when compression
        is off, the request is under its budget, or a held lock already defers it); that read is
        ``evaluate_guard``, so its probation and recovery updates still land. ``admission`` is the
        ``(should_compress, block_reason)`` pair a caller already got from the engine for this request
        (``should_compress_info``): its reason is used and the latches are not read again."""
        return self._verdict(snapshot, now_monotonic=now_monotonic, now_wall=now_wall, admission=admission)[0]

    def _verdict(
        self, snapshot: CompactionSnapshot, *, now_monotonic: float, now_wall: float,
        admission: tuple[bool, str | None] | None = None,
    ) -> tuple[CompactionDecision, GuardDecision | None]:
        """``evaluate`` plus the latch reading it made (None when it made none)."""
        from agent.compaction.decision import CompactionGuard, evaluate_compaction_decision

        enabled = self.policy.enabled
        decision = evaluate_compaction_decision(snapshot, CompactionGuard(enabled=enabled))
        if decision.action in ("none", "defer_lock"):
            return decision, None
        latches = None
        if admission is None:
            trigger = Trigger.OVERFLOW if snapshot.is_overflow else Trigger.PRE_API
            latches = self.evaluate_guard(trigger, now_monotonic=now_monotonic, now_wall=now_wall)
            admission = (latches.allow, latches.reason)
        allowed, reason = admission
        guard = CompactionGuard(block_reason=None if allowed else (reason or "blocked"), enabled=enabled)
        return evaluate_compaction_decision(snapshot, guard), latches

    def _request_snapshot(self, request_tokens: int, *, overflow: bool) -> CompactionSnapshot:
        """The facts a bare request size gives: no lock, prepared pass or window fit is known here."""
        from agent.compaction.decision import CompactionSnapshot

        policy = self.policy
        return CompactionSnapshot(
            prompt_tokens=request_tokens, threshold_tokens=policy.threshold, context_window=policy.context_length,
            strategy="sync", prepared_enabled=False, lock_held=False, turn_fits_window=False,
            has_pending_prepared=False, is_overflow=overflow, new_messages_since_last_compaction=0,
        )

    def _guard_decision(
        self, snapshot: CompactionSnapshot, *, now_monotonic: float, now_wall: float,
    ) -> GuardDecision:
        """``evaluate`` reported in the ``GuardDecision`` shape admission callers read."""
        decision, latches = self._verdict(snapshot, now_monotonic=now_monotonic, now_wall=now_wall)
        if decision.reason == "disabled":
            return _DISABLED
        if latches is None:
            return _BELOW_THRESHOLD
        return latches

    def before_request(
        self, request_tokens: int, *, now_monotonic: float, now_wall: float, trigger: Trigger = Trigger.PRE_API,
    ) -> GuardDecision:
        """Should this request be compacted first? Threshold, then the latches for *trigger*:
        elective (``PRE_API``) honours every latch; the re-check after a provider overflow
        (``OVERFLOW``) measures the rebuilt request against the threshold (post-truncation) and
        bypasses the elective cooldown, never the breaker or structural backoff. Decided by ``evaluate``."""
        self.last_prompt_tokens = max(0, request_tokens)
        snapshot = self._request_snapshot(request_tokens, overflow=trigger_class(trigger) is TriggerClass.OVERFLOW)
        if snapshot.is_overflow:
            snapshot = replace(snapshot, post_truncation_tokens=request_tokens)
        return self._guard_decision(snapshot, now_monotonic=now_monotonic, now_wall=now_wall)

    def on_overflow(
        self, error_message: str, request_tokens: int, *, now_monotonic: float, now_wall: float,
    ) -> tuple[CompactionPolicy, GuardDecision]:
        """The provider rejected *request_tokens* as too long. Learn any window it states (never
        larger than the one we had), then admit recovery past the elective cooldown (via ``evaluate``;
        ``compression.enabled: false`` forbids overflow recovery too)."""
        self.last_prompt_tokens = max(0, request_tokens)
        stated = stated_window(error_message)
        if stated is not None:
            self.policy = _clamp_policy(self.policy, stated)
        snapshot = self._request_snapshot(request_tokens, overflow=True)
        return self.policy, self._guard_decision(snapshot, now_monotonic=now_monotonic, now_wall=now_wall)

    def manual_check(self, message_count: int, *, min_messages: int = MANUAL_MIN_MESSAGES) -> GuardDecision:
        """``/compress``: the user's explicit ask clears every automatic latch and is refused only
        when there is too little conversation to summarize."""
        self.guard_snapshot = GuardSnapshot(
            anti_thrash_recovery_seconds=self.guard_snapshot.anti_thrash_recovery_seconds,
        )
        return _TOO_FEW_MESSAGES if message_count < min_messages else _ALLOW

    # -- the pass ----------------------------------------------------------------------------

    def run(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        trigger: Trigger,
        engine: EngineAdapter,
        now_monotonic: float,
        now_wall: float,
        focus: str | None = None,
    ) -> CompactionReport:
        """Run one admitted pass through *engine* and fold its outcome into the latches.

        A real summary clears every latch; a fallback or an abort arms the summary cooldown; a pass
        that grew the rows or reclaimed nothing counts one ineffective strike. *now_wall* is part of
        the uniform clock pair; this pass reads only the monotonic clock.
        """
        del now_wall
        rows: Messages = [dict(m) for m in messages]
        before_rows = len(rows)
        before_tokens = engine.count_tokens(rows)
        tclass = trigger_class(trigger)
        try:
            result = engine.compact(
                list(rows),
                current_tokens=before_tokens,
                focus=focus,
                force=tclass is TriggerClass.MANUAL,
                bypass_cooldown=tclass is TriggerClass.OVERFLOW,
            )
        except Exception as exc:  # a plugin engine may raise anything; the rows stay as they were
            logger.warning("compaction engine raised on %s; rows left unchanged", trigger, exc_info=True)
            return self._finish(
                CompactionOutcome.ABORTED, rows, before_tokens, before_tokens, now_monotonic,
                error=f"{type(exc).__name__}: {exc}",
            )
        after_tokens = engine.count_tokens(result.messages)
        if result.aborted:
            outcome = CompactionOutcome.ABORTED
        elif after_tokens > before_tokens:
            outcome = CompactionOutcome.GREW
        elif after_tokens == before_tokens:
            outcome = CompactionOutcome.NOTHING
        elif result.fallback_used:
            outcome = CompactionOutcome.FALLBACK
        else:
            outcome = CompactionOutcome.COMPACTED
        kept = result.messages if outcome in (CompactionOutcome.COMPACTED, CompactionOutcome.FALLBACK) else rows
        return self._finish(
            outcome, kept, before_tokens, after_tokens if kept is not rows else before_tokens, now_monotonic,
            before_rows=before_rows,
        )

    def _finish(
        self,
        outcome: CompactionOutcome,
        kept: Messages,
        before_tokens: int,
        after_tokens: int,
        now_monotonic: float,
        *,
        before_rows: int | None = None,
        error: str | None = None,
    ) -> CompactionReport:
        snap = self.guard_snapshot
        if outcome is CompactionOutcome.COMPACTED:
            snap = GuardSnapshot(anti_thrash_recovery_seconds=snap.anti_thrash_recovery_seconds)
        elif outcome is CompactionOutcome.FALLBACK:
            # The window was reclaimed, so no strike, but the summary model failed: bench it.
            snap = GuardSnapshot(
                summary_failure_cooldown_until=now_monotonic + SUMMARY_FAILURE_COOLDOWN_SECONDS,
                anti_thrash_recovery_seconds=snap.anti_thrash_recovery_seconds,
            )
        elif outcome is CompactionOutcome.ABORTED:
            snap = replace(snap, summary_failure_cooldown_until=now_monotonic + SUMMARY_FAILURE_COOLDOWN_SECONDS)
        else:
            snap = replace(snap, ineffective_count=snap.ineffective_count + 1)
        self.guard_snapshot = snap
        if outcome in (CompactionOutcome.COMPACTED, CompactionOutcome.FALLBACK):
            self.compaction_count += 1
            self.last_prompt_tokens = after_tokens
        return CompactionReport(
            outcome=outcome,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            before_rows=len(kept) if before_rows is None else before_rows,
            after_rows=len(kept),
            error=error,
            messages=kept,
        )

    # -- boundary ----------------------------------------------------------------------------

    def rebase(self, policy: CompactionPolicy) -> None:
        """Sync to the host's current *policy*: it becomes both the window and the baseline ``reset``
        returns to. The host engine owns the window (``RouteCompactionPlan`` reads it there), so a clamp
        from ``on_overflow`` lasts only until the host's next read: adopted, the host's policy carries
        it; ignored or replaced by a model switch, it is gone. Latches and counters are untouched."""
        self._initial_policy = self.policy = policy

    def release_stated_window(self) -> None:
        """Drop the clamp ``on_overflow`` made, once the host has read it: from there the engine's own
        window decides. Kept, it outlived a model switch and shrank the next model's window."""
        self.policy = self._initial_policy

    def reset(self) -> None:
        """Forget everything this session learned: latches, counters, and any stated window."""
        self.policy = self._initial_policy
        self.guard_snapshot = GuardSnapshot()
        self.last_prompt_tokens = 0
        self.compaction_count = 0
