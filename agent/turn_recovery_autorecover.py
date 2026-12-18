"""Bounded post-exhaustion auto-recovery ladder for a pre-delivery turn (#85426, #107307).

Runs from ``settle_unrecovered_error`` once ``max_retries`` is spent AND the fallback chain has
nothing left to move to (fallback stays first). While the provider is only *temporarily* away
(5xx, overloaded/529, connect/read timeouts) and no answer text has reached the user yet, the
turn parks with a visible countdown instead of ending in "API failed after N retries", then
re-enters the ordinary retry loop. Cycles: ``agent.auto_recovery_cycles`` (default 5) with a
jittered 15/30/60/60/60 s schedule; a provider ``Retry-After`` wins up to 120 s. Non-retryable
classes (auth, format, content policy, billing, entitlement) never enter, and an interrupt
cancels the wait cleanly. Overload-class errors use this same schedule — there is no separate
overload backoff path.

A provider that reports its resource *reserved* (HTTP 503 with an error code ending in
``_reserved``, e.g. a local model gateway's ``gpu_reserved`` while a render holds the GPU) is
busy on purpose and will come back. That wait does not spend cycles: the turn parks, honouring
the provider's ``Retry-After``, for up to ``agent.reserved_wait_max_seconds`` (default 6 h)
before the ordinary ladder takes over.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from agent.error_classifier import TRANSIENT_REASONS

logger = logging.getLogger("agent.conversation_loop")

_LADDER_BASE_DELAY_S = 15.0
_LADDER_CAP_S = 60.0
# A provider that names its own cooldown knows better than the schedule, within reason.
_RETRY_AFTER_CAP_S = 120.0

# How the user stops the wait on this surface; the ladder text must say so plainly.
_STOP_HINTS = {
    "cli": "press Esc to stop",
    "tui": "press Esc to stop",
    "desktop": "press Esc to stop",
    "api_server": "cancel the request to stop",
    "cron": "",
}
_DEFAULT_STOP_HINT = "send /stop to cancel"


def apply_recovery_settings(agent: Any, section: dict) -> None:
    """Read the ``agent`` config section's recovery settings onto *agent* (agent_init._apply_agent_section).

    ``auto_recovery_cycles`` bounds the post-exhaustion cycles once retries AND the fallback chain are
    spent on a transient outage (0 disables the ladder). ``reserved_wait_max_seconds`` bounds how long a
    provider that reports its resource reserved (503 ``*_reserved``, e.g. a local gateway's ``gpu_reserved``
    while a render holds the GPU) is waited out without spending cycles (0 treats it like any outage)."""
    try:
        agent._auto_recovery_cycles = max(int(section.get("auto_recovery_cycles", 5)), 0)
    except (TypeError, ValueError):
        agent._auto_recovery_cycles = 5
    try:
        agent._reserved_wait_max_seconds = max(float(section.get("reserved_wait_max_seconds", 21600)), 0.0)
    except (TypeError, ValueError):
        agent._reserved_wait_max_seconds = 21600.0


def auto_recovery_cycles(agent: Any) -> int:
    """Configured ``agent.auto_recovery_cycles`` (0 disables the ladder)."""
    return max(int(getattr(agent, "_auto_recovery_cycles", 0) or 0), 0)


def ladder_wait_seconds(cycle: int, api_error: Any) -> float:
    """Wait before recovery ``cycle`` (1-based): jittered 15/30/60/60/60 s, or the provider's
    ``Retry-After`` when present (honoured past the 60 s cap, up to 120 s)."""
    from agent.retry_utils import jittered_backoff, provider_retry_after_seconds
    retry_after = provider_retry_after_seconds(api_error)
    if retry_after is not None:
        return min(retry_after, _RETRY_AFTER_CAP_S)
    return jittered_backoff(cycle, base_delay=_LADDER_BASE_DELAY_S, max_delay=_LADDER_CAP_S, jitter_ratio=0.2)


_RESERVED_DEFAULT_WAIT_S = 60.0


def provider_reserved(api_error: Any) -> bool:
    """True when a 503 says the provider holds its resource back on purpose (code ``*_reserved``)."""
    if getattr(api_error, "status_code", None) != 503:
        return False
    codes = [getattr(api_error, "code", None)]
    body = getattr(api_error, "body", None)
    if isinstance(body, dict):
        nested = body.get("error")
        codes += [body.get("code"), nested.get("code") if isinstance(nested, dict) else None]
    return any(isinstance(c, str) and c.endswith("_reserved") for c in codes)


def reserved_wait_open(agent: Any, _retry: Any) -> bool:
    """Start (or continue) the reserved-resource wait; False once ``reserved_wait_max_seconds`` is spent."""
    limit = float(getattr(agent, "_reserved_wait_max_seconds", 0) or 0)
    if limit <= 0:
        return False
    now = time.monotonic()
    if not getattr(_retry, "reserved_wait_started", 0.0):
        _retry.reserved_wait_started = now
    return now - _retry.reserved_wait_started < limit


def ladder_eligible(agent: Any, classified: Any) -> bool:
    """True when the ladder may engage: cycles configured, a transient transport verdict (auth, format,
    policy, billing, overflow ... are deterministic for this request), and no answer text streamed to
    the user yet (delivered text is never replayed by this path)."""
    if auto_recovery_cycles(agent) <= 0 or classified.reason not in TRANSIENT_REASONS:
        return False
    streamed = getattr(agent, "_current_streamed_assistant_text", "") or ""
    return not agent._has_content_after_think_block(streamed)


def ladder_notice(agent: Any, *, wait_s: float, cycle: int, total: int) -> str:
    hint = _STOP_HINTS.get(str(getattr(agent, "platform", "") or "").lower(), _DEFAULT_STOP_HINT)
    text = f"⏳ Provider temporarily unavailable — retrying automatically in {wait_s:.0f}s (cycle {cycle}/{total})"
    return f"{text}; {hint}" if hint else text


def auto_recover_after_exhaustion(
    agent: Any, api_error: Any, classified: Any, _retry: Any, *, messages: Any,
    conversation_history: Any, api_call_count: int,
) -> Optional[dict[str, Any]]:
    """Run one recovery cycle after retries + fallback exhausted. Returns ``{"action": "continue"}``
    when the wait completed (caller zeroes ``retry_count`` and re-enters the retry loop),
    ``{"action": "break"}`` when a steering correction arrived mid-wait, ``{"action": "return",
    "result": …}`` when the user interrupted, and ``None`` when the ladder does not apply or is spent."""
    from agent.turn_interrupt_exit import interruptible_backoff_sleep

    if not ladder_eligible(agent, classified):
        return None
    if provider_reserved(api_error) and reserved_wait_open(agent, _retry):
        return _wait_for_reserved(agent, api_error, _retry, messages=messages,
                                  conversation_history=conversation_history, api_call_count=api_call_count)
    total = auto_recovery_cycles(agent)
    used = int(getattr(_retry, "auto_recovery_cycles_used", 0) or 0)
    if used >= total:
        agent._emit_diagnostic_status(
            f"⏳ Automatic recovery gave up after {total} cycles — the provider is still unavailable."
        )
        return None
    cycle = used + 1
    _retry.auto_recovery_cycles_used = cycle
    wait_s = ladder_wait_seconds(cycle, api_error)
    notice = ladder_notice(agent, wait_s=wait_s, cycle=cycle, total=total)
    # Durable line on every surface (CLI print, TUI status.update, gateway bubble, api_server SSE)
    # plus the live wait line (spinner / thinking.delta / activity heartbeat).
    agent._emit_diagnostic_status(notice)
    agent._emit_diagnostic_wait(notice)
    logger.warning(
        "%sProvider unavailable (%s) — auto-recovery cycle %d/%d, retrying in %.0fs %s",
        agent.log_prefix, classified.reason.value, cycle, total, wait_s, agent._client_log_context(),
    )
    interrupted = interruptible_backoff_sleep(
        agent, wait_s, _retry, messages=messages, conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected during automatic recovery wait, aborting.",
        interrupt_text=f"Operation interrupted: waiting for the provider to recover (cycle {cycle}/{total}).",
        activity_label=f"auto-recovery wait ({cycle}/{total})",
    )
    if interrupted is not None:
        return {"action": "return", "result": interrupted}
    if _retry.restart_with_redirected_messages:
        return {"action": "break"}
    return {"action": "continue"}


def _wait_for_reserved(
    agent: Any, api_error: Any, _retry: Any, *, messages: Any, conversation_history: Any, api_call_count: int,
) -> dict[str, Any]:
    """One wait on a reserved provider. Spends no recovery cycle; same return contract as the ladder."""
    from agent.retry_utils import provider_retry_after_seconds
    from agent.turn_recovery import interruptible_backoff_sleep

    wait_s = provider_retry_after_seconds(api_error) or _RESERVED_DEFAULT_WAIT_S
    waited_min = (time.monotonic() - _retry.reserved_wait_started) / 60
    limit_min = float(getattr(agent, "_reserved_wait_max_seconds", 0) or 0) / 60
    hint = _STOP_HINTS.get(str(getattr(agent, "platform", "") or "").lower(), _DEFAULT_STOP_HINT)
    notice = (f"⏳ The model is reserved by the provider (e.g. a GPU job) — waiting {wait_s:.0f}s more "
              f"({waited_min:.0f} of up to {limit_min:.0f} min)")
    notice = f"{notice}; {hint}" if hint else notice
    agent._emit_diagnostic_status(notice)
    agent._emit_diagnostic_wait(notice)
    logger.warning(
        "%sProvider reserved — waiting %.0fs (%.0f of %.0f min) %s",
        agent.log_prefix, wait_s, waited_min, limit_min, agent._client_log_context(),
    )
    interrupted = interruptible_backoff_sleep(
        agent, wait_s, _retry, messages=messages, conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected while waiting for a reserved provider, aborting.",
        interrupt_text="Operation interrupted: waiting for the provider's reserved resource.",
        activity_label="reserved-provider wait",
    )
    if interrupted is not None:
        return {"action": "return", "result": interrupted}
    if _retry.restart_with_redirected_messages:
        return {"action": "break"}
    return {"action": "continue"}
