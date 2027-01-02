"""``CompactionTurnState``: the per-agent compaction bookkeeping, as one typed, owned value.

The turn loop keeps an attempt counter, the overflow-deferral streak and the cooldown-resend record as
loose agent attributes (``agent._overflow_deferral_streak``, ``agent._overflow_cooldown_resend``, a
loop-local ``compression_attempts``) that compaction reads with ``getattr``/``vars(agent).get``. This class
holds the same state with the same rules, so the owner of a decision can move it here and every reader
reads a declared field.

Rules it keeps (each matching today's behaviour in ``agent.compaction.turn.preflight_flow``):

* A deferral streak, a cooldown-resend record and an overflow undercount belong to the session stamp they were
  recorded under: a read under any other stamp sees no streak, no record and no undercount.
* Progress (a committed compaction or an answered request) ends the streak and forgets the record.
* A cooldown-resend record is consumed by the read that judges it.
* The attempt counter never goes below zero; a refund of an attempt that was never counted is a no-op.

Importing this module loads only the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Optional

__all__ = ["CompactionTurnState", "CooldownResend", "SessionStamp"]

# ``(session_id, session-reset epoch)``: see ``preflight_flow._session_stamp``.
SessionStamp = tuple[Any, int]


@dataclass(frozen=True, slots=True)
class CooldownResend:
    """A provider-rejected request resent during a summary cooldown on a local fit estimate."""

    stamp: SessionStamp
    window: int
    cooldown_until: float

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 0:
            raise ValueError(f"CooldownResend.window={self.window!r}: must be an int >= 0")

    def holds(self, stamp: SessionStamp, now_monotonic: float) -> bool:
        """Recorded under ``stamp`` and its cooldown has not lapsed at ``now_monotonic``."""
        return self.stamp == stamp and now_monotonic < self.cooldown_until


@dataclass(slots=True)
class CompactionTurnState:
    """Compaction bookkeeping one agent owns across the requests of its turns."""

    compression_attempts: int = 0
    overflow_deferral_streak: int = 0
    overflow_deferral_session: Optional[SessionStamp] = None
    overflow_cooldown_resend: Optional[CooldownResend] = None
    # How far the local estimate fell short of the prompt the provider last rejected; None = the rejection does not
    # vouch for the window Hermes knows, so a local fit proves nothing.
    overflow_undercount: Optional[int] = None
    overflow_undercount_session: Optional[SessionStamp] = None
    compression_attempt_id: Optional[str] = None
    compression_skipped_due_to_lock: bool = False
    # Why compaction is blocked for now (``persistence.store.UNREAD_ROWS_BLOCK`` or a lock reason); None = clear.
    compression_blocked_transient: Optional[str] = None
    request_pressure_anchored: bool = False
    # ``(session_id, pending pass)`` a prepared splice was deferred under (``modes.prepared``); None = none.
    deferred_prepared_pass: Optional[tuple[Any, Any]] = field(default=None, repr=False)
    native_compaction_rejected: bool = False
    # ``(prompt-cache clock event, display route)`` the route-change offload last checked
    # (``stubs.route_change_offload``); None = never.
    route_offload_checked: Optional[tuple[Any, tuple[str, str, str]]] = field(default=None, repr=False)
    # The last attempt's flush-baseline verdict (``transcript_anchors.conversation_history_after_compression``):
    # ``last_compression_attempt_recorded`` says an attempt ran since the turn began, and then
    # ``last_compression_attempt_in_place`` is True (committed in place), False (rotated) or None (aborted, no
    # boundary). ``last_compaction_in_place`` is the older whole-turn flag the gateway re-baselines on.
    last_compression_attempt_recorded: bool = False
    last_compression_attempt_in_place: Optional[bool] = None
    last_compaction_in_place: bool = False
    checkpoint_gate_suppression_count: int = 0
    last_compression_timed_out: bool = False
    # Usage anchors are owned by ``agent.compaction.usage_anchor``; held opaquely here.
    usage_anchor: Any = field(default=None, repr=False)
    turn_base_usage_anchor: Any = field(default=None, repr=False)
    current_response_anchor: Any = field(default=None, repr=False)

    # --- attempt budget ------------------------------------------------------------------------------------

    def count_attempt(self) -> int:
        """Count one compaction attempt; returns the new total."""
        self.compression_attempts = max(0, self.compression_attempts) + 1
        return self.compression_attempts

    def refund_attempt(self) -> int:
        """Give back one attempt that proved nothing; never below zero. Returns the new total."""
        self.compression_attempts = max(0, self.compression_attempts - 1)
        return self.compression_attempts

    def attempts_remaining(self, max_attempts: int) -> int:
        return max(0, max_attempts - max(0, self.compression_attempts))

    # --- overflow deferral streak ---------------------------------------------------------------------------

    def deferral_streak(self, stamp: SessionStamp) -> int:
        """Consecutive overflow deferrals counted under ``stamp``; 0 for a streak from another session."""
        if self.overflow_deferral_session != stamp:
            return 0
        return max(0, self.overflow_deferral_streak)

    def note_overflow_deferral(self, stamp: SessionStamp, *, storage_block: bool) -> int:
        """Record one benign overflow deferral under ``stamp``. A storage block extends this session's
        streak; any other deferral (a lock, a self-clearing signal) resets it. Returns the new streak."""
        streak = self.deferral_streak(stamp) + 1 if storage_block else 0
        self.overflow_deferral_streak = streak
        self.overflow_deferral_session = stamp
        return streak

    def note_overflow_progress(self) -> None:
        """The conversation moved forward: end the deferral streak and forget a cooldown resend."""
        self.overflow_deferral_streak = 0
        self.overflow_cooldown_resend = None

    # --- overflow undercount ---------------------------------------------------------------------------------

    def record_overflow_undercount(self, stamp: SessionStamp, undercount: Optional[int]) -> None:
        """Replace the last rejection's undercount. It survives a committed compaction: the rebuilt request is
        exactly what it is for."""
        self.overflow_undercount = None if undercount is None else max(0, int(undercount))
        self.overflow_undercount_session = stamp

    def undercount(self, stamp: SessionStamp) -> Optional[int]:
        return self.overflow_undercount if self.overflow_undercount_session == stamp else None

    # --- cooldown resend ------------------------------------------------------------------------------------

    def record_cooldown_resend(self, stamp: SessionStamp, window: int, cooldown_until: float) -> CooldownResend:
        record = CooldownResend(stamp, max(0, int(window)), float(cooldown_until))
        self.overflow_cooldown_resend = record
        return record

    def take_cooldown_resend(self, stamp: SessionStamp, now_monotonic: float) -> Optional[CooldownResend]:
        """Consume the resend record; return it only when it still holds for ``stamp`` at ``now_monotonic``."""
        record, self.overflow_cooldown_resend = self.overflow_cooldown_resend, None
        return record if record is not None and record.holds(stamp, now_monotonic) else None

    # --- session boundary -----------------------------------------------------------------------------------

    def reset(self) -> None:
        """Forget everything (``/new``, ``/resume``, ``/branch``): a fresh value's state."""
        fresh = CompactionTurnState()
        for slot in fields(CompactionTurnState):
            setattr(self, slot.name, getattr(fresh, slot.name))
