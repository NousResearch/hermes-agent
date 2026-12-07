"""Which cron runs may reach memory providers: only a run that delivered a reply.

A cron agent runs with memory on (``agent_context="cron"``), so a provider that keeps cron turns
was handed every fire, and a quiet ``[SILENT]`` fire stored the job's own instructions again.
:class:`CronRunRetention` records the run's outcome once, from its final reply. The manager asks it
before each hand-off (``sync_turn``, ``queue_prefetch``, ``on_session_end``).
"""
from __future__ import annotations

from typing import Any, Literal, Optional

_UNDELIVERED_PLACEHOLDERS = frozenset({"(No response generated)"})


def _text_of(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def cron_reply_is_undelivered(reply: Any) -> bool:
    """True when the scheduler would deliver nothing for this final reply: empty, a placeholder,
    a silence marker (the scheduler's own matcher), or exactly a no-reply explainer the turn finalizer
    adds after an abnormal empty turn (the scheduler's own exact-variant matcher strips it to empty)."""
    from agent.turn_explainers import is_turn_explainer_reply
    from gateway.response_filters import is_autonomous_silence_response

    text = _text_of(reply).strip()
    return (not text or text in _UNDELIVERED_PLACEHOLDERS or is_autonomous_silence_response(text)
            or is_turn_explainer_reply(text))


class CronRunRetention:
    """One cron run's memory outcome. Inactive (always allows) outside ``agent_context="cron"``."""

    def __init__(self, agent_context: str = "primary") -> None:
        self.active = agent_context == "cron"
        self.outcome: Literal["pending", "delivered", "undelivered"] = "pending"

    def admit_turn(self, reply: Any) -> bool:
        """Record the run's final reply; True when its turn may be synced to providers."""
        if not self.active:
            return True
        self.outcome = "undelivered" if cron_reply_is_undelivered(reply) else "delivered"
        return self.outcome == "delivered"

    def admits_followups(self) -> bool:
        """``queue_prefetch`` after the turn: blocked once the run is known to have delivered nothing."""
        return self.outcome != "undelivered"

    def admits_session_end(self, messages: Optional[list[dict[str, Any]]]) -> bool:
        """``on_session_end``: decided by the synced reply, else (no turn synced, e.g. an empty reply)
        by the transcript's last assistant message."""
        if not self.active or self.outcome != "pending":
            return self.outcome != "undelivered"
        final = next((m for m in reversed(messages or []) if isinstance(m, dict) and m.get("role") == "assistant"),
                     None)
        if final is None or final.get("tool_calls"):
            return True
        return not cron_reply_is_undelivered(final.get("content"))
