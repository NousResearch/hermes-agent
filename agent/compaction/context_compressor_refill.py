"""Rapid-refill guard: stop electing summaries that buy only a few calls of headroom.

A compaction that lands barely under the threshold passes the anti-thrash verdict (the prompt
"cleared"), yet ordinary tool output pushes it back over within a call or two, and the session
pays for a fresh summary every few calls. This watch scores each completed compaction by the
provider's real post-compaction prompt count and by how many provider calls it lasted. Three
consecutive marginal, rapid refills trip it; automatic (elective) compaction then pauses with a
one-time warning. Hard overflow recovery and manual /compress bypass it, and a refill driven by
one large new input (an attachment) is neutral: it neither strikes nor resets the streak.
"""

from __future__ import annotations

# Post-compaction headroom under this share of the threshold is marginal.
MARGINAL_HEADROOM_FRACTION = 0.10
# Crossing the threshold again within this many provider calls is an immediate refill.
RAPID_REFILL_CALLS = 3
# Consecutive marginal rapid refills that pause elective compaction.
RAPID_REFILL_STRIKES = 3
# One step this large (share of the threshold) is new input, not refill pressure.
LARGE_INPUT_FRACTION = 0.25

RAPID_REFILL_REASON = "rapid_refill"
RAPID_REFILL_WARNING_TEMPLATE = (
    "⚠ Automatic summaries keep refilling: the last {strikes} each left ~{floor:,} of {threshold:,} tokens "
    "in use (system prompt, tools and recent turns kept verbatim), and context crossed the threshold again "
    "within {calls} call(s). Pausing automatic summaries; overflow recovery still runs. Run /compress <topic> "
    "for a narrower summary, or /new for a fresh handoff."
)


class RefillWatch:
    """Per-session rapid-refill bookkeeping (in memory; a fresh compressor starts unarmed)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.strikes = 0
        self.tripped = self.warned = False
        self._armed = False
        self._marginal = False
        self._large_step = False
        self._calls = 0
        self._last_reading = 0
        self.floor = self.calls_at_trip = 0

    def note_cleared(self, tokens: int, threshold: int) -> None:
        """First real reading after a completed compaction, under the threshold."""
        self._armed, self._calls, self._last_reading, self._large_step = True, 0, tokens, False
        self._marginal = threshold > 0 and (threshold - tokens) < threshold * MARGINAL_HEADROOM_FRACTION
        if not self._marginal:
            # A compaction with real headroom proves summaries help again.
            self.strikes, self.tripped, self.warned = 0, False, False
        else:
            self.floor = tokens

    def note_not_cleared(self) -> None:
        """A compaction that failed to clear is the ineffective breaker's verdict, not ours."""
        self._armed = False
        if not self.tripped:
            self.strikes = 0

    def note_reading(self, tokens: int, threshold: int = 0) -> None:
        """A later provider response: one more useful call since the last compaction."""
        if self._armed:
            if threshold > 0 and tokens - self._last_reading >= threshold * LARGE_INPUT_FRACTION:
                self._large_step = True
            self._calls += 1
            self._last_reading = tokens

    def note_over_threshold(self, tokens: int, threshold: int) -> None:
        """A threshold crossing at ``tokens``; score the compaction it would replace (once)."""
        if not self._armed:
            return
        self._armed = False
        if self._large_step or (threshold > 0 and tokens - self._last_reading >= threshold * LARGE_INPUT_FRACTION):
            return
        if not (self._marginal and self._calls <= RAPID_REFILL_CALLS):
            self.strikes = 0
            return
        self.strikes += 1
        if self.strikes >= RAPID_REFILL_STRIKES and not self.tripped:
            self.tripped, self.calls_at_trip = True, self._calls

    def take_warning(self, threshold: int) -> str | None:
        """Return the formatted warning once per trip, else None."""
        if self.warned:
            return None
        self.warned = True
        return self.warning(threshold)

    def warning(self, threshold: int) -> str:
        return RAPID_REFILL_WARNING_TEMPLATE.format(
            strikes=RAPID_REFILL_STRIKES, floor=self.floor, threshold=threshold, calls=self.calls_at_trip,
        )
