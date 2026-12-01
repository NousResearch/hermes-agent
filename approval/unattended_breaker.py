"""Unattended-mode denial circuit breaker and deny-mode helper for :mod:`approval.gate`.

Owns the unattended deny-mode evaluation (cron, ``-q`` single-query, and unattended turns)
and its denial-breaker accounting/wording. Reads facade-owned session state (``_lock``,
``_denial_tally``, ``_record_denial``, ``_reset_denials``) through ``approval.gate`` at call
time so all denial state stays single-sourced.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from approval.context import get_current_session_key
from approval.detection.remote_vcs import detect_remote_writes

if TYPE_CHECKING:
    from approval.gate import _Unattended

logger = logging.getLogger("approval.gate")


def _unattended_breaker_addendum(session_key: str) -> str:
    """Breaker text for a context where no human can answer a prompt (cron / -q / unattended).

    The smart-gate wording names a security reviewer and ``/approve``; neither exists here, and
    the block message just above already names the only lever (``approvals.<ctx>_mode``). Repeating
    that advice here would contradict the breaker's own instruction to stop.
    """
    from approval import gate as _a

    with _a._lock:
        count = _a._denial_tally.get(session_key, 0)
    threshold = _a._get_denial_breaker_threshold()
    if threshold <= 0 or count < threshold:
        return ""
    logger.warning(
        "Unattended-approval circuit breaker tripped for session %s: %d consecutive denials (threshold %d)",
        session_key, count, threshold,
    )
    return (
        f" CIRCUIT BREAKER: {count} consecutive commands were blocked and nobody is present to "
        "approve them. STOP attempting variations of this operation. Do the rest of the task "
        "without it, or report the blocked operation to the user and end the run."
    )


def _unattended_denial_context() -> _Unattended | None:
    """The first active unattended context that resolves denials, or None when a human could answer.

    Resolved before the floor and scan-incomplete gates so their refusals count toward the same
    breaker; a cron agent retrying a hardline command or an unreadable payload has the same
    no-progress loop as one retrying a pattern-flagged command.
    """
    from approval import gate as _a

    for ctx in _a._unattended_contexts():
        if ctx.mode() == "deny":
            return ctx
    return None


def _note_unattended_denial(result: dict, ctx: _Unattended | None) -> dict:
    """Count a refusal toward the breaker and append its stop text, in an unattended deny context only."""
    if ctx is None or result.get("approved"):
        return result
    from approval import gate as _a

    session_key = get_current_session_key()
    _a._record_denial(session_key)
    addendum = _unattended_breaker_addendum(session_key)
    if not addendum:
        return result
    return {**result, "message": (result.get("message") or "") + addendum}


def _unattended_deny(command: str, ctx: _Unattended) -> dict | None:
    """Deny-mode handling for one unattended context (cron / -q / webhook); None = allow.

    A denial counts toward the same consecutive-denial breaker the smart gate uses. Without
    it an unattended run has no stop signal at all: the agent sees a plain ``BLOCKED`` tool
    result with no escalating text, retries a variation, and — with ``agent.max_turns``
    unbounded by default — can repeat for as long as the turn lives. Each repeat grows the
    context it replays, so the loop burns provider spend while doing no work (2026-12-01:
    849 repeats of one refused command, ~2.35e8 tokens, and a fallback model's balance
    drained to zero). The breaker's counters are process-local and reset when the command
    is finally allowed or the session ends (``clear_session``).
    """
    if ctx.mode() != "deny":
        return None
    from approval import gate as _a

    session_key = get_current_session_key()

    def block(subject: str, noun: str = "dangerous commands",
              advice: str = "Find an alternative approach that avoids this command.") -> dict:
        _a._record_denial(session_key)
        return {"approved": False, "message": ctx.block_message(subject, noun=noun, advice=advice)
                + _unattended_breaker_addendum(session_key)}

    pending = _a._unapproved_findings(command, _a._is_permanently_approved)
    if pending is not None:
        keys, description = pending
        result = block(f"Command flagged as dangerous ({description})")
        if ctx.name == "single_query":
            result.update(pattern_key=keys[0], description=description)
        return result
    # A person's own turn (attended, or -q) runs these unprompted; a turn Hermes started may not.
    if ctx.person_asked:
        return None
    writes = [key for key in detect_remote_writes(command) if not _a._is_permanently_approved(key)]
    if not writes:
        # Nothing left to deny (e.g. a permanent allowlist grant now covers it): the run is making
        # progress again, so the consecutive-denial streak must not carry into the next refusal.
        _a._reset_denials(session_key)
        return None
    description = "; ".join(writes)
    return block(f"Command writes to a remote repository ({description})", noun="remote repository writes",
                 advice="Do not retry it by another route; leave the merge or push for the user and report "
                        "that it is waiting for them.")
