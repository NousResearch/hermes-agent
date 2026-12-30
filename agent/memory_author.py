"""The author of a turn as memory providers get it, when a job rather than a person or a bot wrote it."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Optional

# A cron report delivered into Bot Chat. Not a bot for the rest of the turn: the bot-to-bot loop guard
# (``agent/bot_chain.py``) counts a bot author's message as a teammate's, and a report is none.
SCHEDULER_AUTHOR = {"id": "cron:scheduler", "name": "Scheduled job", "is_bot": False}

# True while the turn of a report runs, set from the admitted row by the gateway (in process) and from
# the validated bootstrap (managed worker). An author id is the sender's own choice and proves nothing.
cron_report_turn: ContextVar[bool] = ContextVar("cron_report_turn", default=False)


def is_cron_report(payload: dict[str, Any]) -> bool:
    """Whether an admitted row's payload is a report: the Bot Chat door accepts ``notice`` only from
    cron, which names no author there."""
    return (payload.get("local_automation_v1") or {}).get("presentation") == "notice"


def memory_turn_author(author: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """*author* for a memory provider: the scheduler of a report's turn counts as a bot there, because
    that flag is how a provider tells a turn from the person's own words (#163712)."""
    if cron_report_turn.get() and isinstance(author, dict) and author.get("id") == SCHEDULER_AUTHOR["id"]:
        return {**author, "is_bot": True}
    return author
