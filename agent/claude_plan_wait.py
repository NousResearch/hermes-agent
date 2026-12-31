"""A spent Claude plan and the person waiting on it.

A Claude subscription refuses with a 429 whose window can be hours away, while the retry loop sleeps
``RETRY_AFTER_CAP_S`` per attempt: the chat looked hung for 20 minutes and a /model pick stayed queued behind it.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.anthropic_credentials import is_native_anthropic_host
from agent.error_classifier import FailoverReason


def _on_claude(agent: Any, reason: Any, base_url: Any) -> bool:
    return (reason == FailoverReason.rate_limit and getattr(agent, "api_mode", None) == "anthropic_messages"
            and is_native_anthropic_host(base_url))


def _person_waits(agent: Any) -> bool:
    """A person sent this turn and is watching it, on positive evidence only: the client label the gateway
    stamps on typed input (never on a prompt a client marks ``automatic``), or the mark an in-process CLI or TUI
    host sets. An unmarked turn (a /goal or /loop round, a wake) has nobody to send /retry: it waits. So does a /bg
    task or a fork of the chat (the background review), which runs in the typed turn's context."""
    from agent.codex_persistent_turn import is_side_agent
    from agent.fallback_notice import fallback_notice_hidden
    from agent.session_source import is_attended
    from gateway.session_surface import surface_turn_client
    typed = getattr(agent, "_typed_turn_pending", False) is True or surface_turn_client() is not None
    return typed and is_attended(agent) and not is_side_agent(agent) and not fallback_notice_hidden(agent)


def plan_limit_ends_turn(agent: Any, reason: Any, context: Optional[dict[str, Any]], base_url: Any) -> bool:
    """True when a watched turn meets a Claude plan limit that resets later than a person sits through. A
    Console API key's per-minute bucket reopens on time and keeps its wait. The refusal's words prove nothing:
    an account whose windows are open sends the same ones (#131360)."""
    from agent.fallback_cooldown import switch_deferred_by_reset
    from agent.provider_error_resets import body_reset
    from agent.retry_utils import LIVE_RETRY_WAIT_CAP_S
    if not context or context.get("account_window_open") or not _on_claude(agent, reason, base_url):
        return False
    if not (context.get("subscription_window") or getattr(agent, "_is_anthropic_oauth", False)):
        return False
    reset = body_reset(context)
    return (reset is not None and reset[1] > LIVE_RETRY_WAIT_CAP_S and _person_waits(agent)
            and not switch_deferred_by_reset(agent, reason, reset[0]))


def stated_reset(agent: Any, classified: Any, base_url: Any, limit_reset: Optional[float]) -> Optional[float]:
    """The reset the failure text names. Claude sends the plan window's reset beside a shorter ``Retry-After``:
    take the window's, as the "Limit resets at" line does, or one message gives two times."""
    reset_at = classified.error_context.get("reset_at")
    return limit_reset or reset_at if _on_claude(agent, classified.reason, base_url) else reset_at
