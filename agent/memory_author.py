"""The author of a turn as memory providers get it, when a job rather than a person or a bot wrote it."""

from __future__ import annotations

from typing import Any, Optional

# A cron report delivered into Bot Chat. Not a bot for the rest of the turn: the bot-to-bot loop guard
# (``agent/bot_chain.py``) counts a bot author's message as a teammate's, and a report is none.
SCHEDULER_AUTHOR = {"id": "cron:scheduler", "name": "Scheduled job", "is_bot": False}


def memory_turn_author(author: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """*author* for a memory provider: the scheduler counts as a bot there, because that flag is how a
    provider tells a turn from the person's own words (#163712)."""
    if isinstance(author, dict) and author.get("id") == SCHEDULER_AUTHOR["id"]:
        return {**author, "is_bot": True}
    return author
