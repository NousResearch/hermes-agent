"""The one verdict every automatic compaction site reads: should this request compact, and how?

Turn preflight, provider-overflow recovery and the prepared-pass deferral each used to re-derive
"compact now, defer, or skip" from scattered signals, and the copies drifted: a provider-proven
overflow whose pass no-oped on a held lock ended the turn as ``compression_exhausted`` (which
resets the session) on one path and as a soft deferral on another. ``evaluate_compaction_decision``
is the single pure answer; callers gather facts into a ``CompactionSnapshot`` plus the latch owner's
``CompactionGuard`` and act on the returned ``CompactionDecision``.

Invariants that hold by construction:

* A held compaction lock is never proof the transcript cannot compress: the verdict is always the
  benign ``defer_lock`` and never counts toward exhaustion, so a turn that fits the window is sent
  as-is instead of dying.
* After an overflow, a rebuilt request already under the threshold needs no model compaction.
* Only the provider-confirmed ``ineffective`` breaker (or an unrecognised block) is fatal; summary
  cooldowns, structural backoff, rapid refill and unread rows are transient. Only a block that lapses
  on its own clock defers an overflow without limit: ``unread_rows`` (re-armed every turn while the
  session's rows cannot be read) defers at most ``OVERFLOW_DEFERRAL_CAP`` consecutive overflow turns.
* No verdict starts paid work in order to wait for it: ``prepare_bg`` (send now while a background pass
  finishes) needs a pass already pending for this transcript (``has_pending_prepared``). Nothing in the
  snapshot bounds what sending the whole history alongside a fresh pass costs, and on a warm cache it costs
  more than compacting now, so with none pending an over-threshold request compacts now, a request that
  jumped over the threshold after tool results included.
* Overflow recovery bypasses the minimum-new-messages rule; the elective latches (summary cooldown,
  rapid refill) are bypassed where they are read (``CompactionSession.evaluate`` reads an overflow's
  latches past them), so a block reason handed in for an overflow is a fact: the pass was held.

Stdlib only, no I/O, no clocks: a brand-new module, so processes that loaded the older compaction
modules before an update can import it beside them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CompactionAction = Literal[
    "none", "splice_prepared", "prepare_bg", "compact_sync", "native_compact",
    "defer_lock", "skip_guard", "skip_cooldown",
]
CompactionStrategy = Literal["sync", "prepared", "native"]
BlockKind = Literal["transient", "fatal"]

# Block reasons published by ``agent.compaction.guard.block_reason`` and the compressor's
# ``_compression_block_reason``; the prefixed ones carry ``:<seconds>``.
_TRANSIENT_PREFIXES = ("cooldown", "structural_backoff", "recovery_probe")
_TRANSIENT_REASONS = frozenset({"rapid_refill", "unread_rows"})
# Elective-only latches: the guard admits a provider-proven overflow past them (reported as ``skip_cooldown``).
_ELECTIVE_ONLY_PREFIXES = ("cooldown", "rapid_refill")
# Latches that lapse on their own clock; any other transient block may be re-armed every turn.
_SELF_CLEARING_PREFIXES = (*_TRANSIENT_PREFIXES, "rapid_refill")
# Consecutive overflow turns a block that does not lapse on its own may defer before it counts.
OVERFLOW_DEFERRAL_CAP = 2


def block_kind(reason: str) -> BlockKind:
    """``transient`` for a latch that lapses on its own; ``fatal`` for ``ineffective`` or anything unrecognised."""
    head = reason.split(":", 1)[0]
    return "transient" if head in _TRANSIENT_PREFIXES or head in _TRANSIENT_REASONS else "fatal"


@dataclass(frozen=True, slots=True)
class CompactionSnapshot:
    """The facts one automatic compaction decision is made from; gathered by the caller, never re-read."""

    prompt_tokens: int
    threshold_tokens: int
    context_window: int
    strategy: CompactionStrategy
    prepared_enabled: bool
    lock_held: bool
    turn_fits_window: bool  # the request plus its output reserve fits the model window
    has_pending_prepared: bool  # a prepared summary (ready or running) matches this transcript
    is_overflow: bool  # the provider already rejected this request as too long
    new_messages_since_last_compaction: int
    post_truncation_tokens: int | None = None  # the rebuilt request's size after overflow recovery
    overflow_deferrals: int = 0  # consecutive overflow turns already deferred on a block that does not lapse


@dataclass(frozen=True, slots=True)
class CompactionGuard:
    """The latch owner's view for one decision.

    ``block_reason`` is the highest-priority active latch (``agent.compaction.guard.block_reason``
    vocabulary) or None. ``min_new_messages`` > 0 holds automatic passes until that many messages
    arrived since the last completed pass; 0 disables the rule. ``enabled`` mirrors
    ``compression.enabled``.
    """

    block_reason: str | None = None
    min_new_messages: int = 0
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class CompactionDecision:
    """What the caller does now. ``is_benign_deferral`` marks a temporary hold the turn survives (clients
    must not show it as a dropped reply or an error); ``counts_as_exhaustion`` is True only when the no-op
    proves the request cannot be shrunk and may end the turn as ``compression_exhausted``.
    ``budget_tokens`` is the size the request must get under: the threshold, or the window on overflow."""

    action: CompactionAction
    reason: str
    is_benign_deferral: bool
    budget_tokens: int
    counts_as_exhaustion: bool = False


def self_clearing(reason: str) -> bool:
    """Whether block *reason* lapses on its own clock (and so may defer an overflow without limit)."""
    return reason.split(":", 1)[0] in _SELF_CLEARING_PREFIXES


def _elective_only(reason: str) -> bool:
    return reason.split(":", 1)[0] in _ELECTIVE_ONLY_PREFIXES


def evaluate_compaction_decision(snapshot: CompactionSnapshot, guard: CompactionGuard) -> CompactionDecision:
    """The single automatic-compaction verdict for *snapshot* under *guard* (pure and deterministic)."""
    s = snapshot
    overflow = s.is_overflow
    budget = s.context_window if overflow and s.context_window > 0 else s.threshold_tokens

    def verdict(action: CompactionAction, reason: str, *, benign: bool = False, exhausts: bool = False) -> CompactionDecision:
        return CompactionDecision(
            action=action, reason=reason, is_benign_deferral=benign, budget_tokens=budget, counts_as_exhaustion=exhausts,
        )

    if not guard.enabled:
        return verdict("none", "disabled")
    if overflow:
        if s.post_truncation_tokens is not None and s.post_truncation_tokens < s.threshold_tokens:
            return verdict("none", "fits_after_truncation")
    elif s.prompt_tokens < s.threshold_tokens:
        return verdict("none", "below_threshold")
    if s.lock_held:
        return verdict("defer_lock", "lock_held" if s.turn_fits_window else "lock_held_over_window", benign=True)
    reason = guard.block_reason
    if reason:
        if block_kind(reason) == "fatal":
            return verdict("skip_guard", reason, exhausts=overflow and not s.turn_fits_window)
        if overflow and not self_clearing(reason) and s.overflow_deferrals >= OVERFLOW_DEFERRAL_CAP:
            return verdict("skip_guard", f"{reason}:deferral_cap", exhausts=not s.turn_fits_window)
        action: CompactionAction = "skip_cooldown" if _elective_only(reason) else "skip_guard"
        return verdict(action, reason, benign=True)
    if not overflow and guard.min_new_messages > 0 and s.new_messages_since_last_compaction < guard.min_new_messages:
        return verdict("skip_cooldown", "too_few_new_messages", benign=True)
    if s.prepared_enabled and s.has_pending_prepared:
        if s.turn_fits_window and not overflow:
            return verdict("prepare_bg", "prepared_pass_pending", benign=True)
        return verdict("splice_prepared", "overflow" if overflow else "over_window")
    if s.strategy == "native":
        return verdict("native_compact", "overflow" if overflow else "over_threshold")
    return verdict("compact_sync", "overflow" if overflow else "over_threshold")
