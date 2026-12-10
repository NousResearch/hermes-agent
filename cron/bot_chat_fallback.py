"""A routine never creates a Bot Chat (Teknium's ruling).

A bot exists before it has routines, and creating the bot makes its Bot Chat with its intro. So
``bot-chat`` delivery only RESOLVES the target profile's canonical chat by its title, the way the
registry lookup does (``bots.live_delivery._bot_chat_tip``). When there is none, the authority's
deliver door would mint one (``gateway/session_bot.py::_create_bot_chat``, main's
``--create-if-missing``). Instead the run goes where an ordinary run goes: the Inbox, as a normal run
item, or the first home channel when no Inbox client reads the profile. One warning is logged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Optional

logger = logging.getLogger("cron.scheduler")

__all__ = ["with_existing_bot_chats"]


def _target_home(chat_id: str) -> Path:
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home

    return (get_profile_dir(chat_id) if chat_id else get_hermes_home()).resolve()


def _fallback(job: dict, resolve: Callable[..., Optional[dict]]) -> dict:
    """The Inbox, else (no Inbox client reads this profile) the first home channel."""
    from awareness.session import resolve_target
    from cron.inbox import inbox_target
    from persistence_assembly import open_persistence, profile_scope

    platform = resolve_target(open_persistence(profile_scope())).platform
    return (resolve(job, platform) if platform else None) or inbox_target()


def with_existing_bot_chats(job: dict, targets: Sequence[dict],
                            resolve: Callable[..., Optional[dict]]) -> Iterator[dict]:
    """``targets`` with each ``bot-chat`` target whose profile has no canonical chat replaced by the
    run's ordinary destination (once, however many such targets). ``resolve(job, platform)`` is the
    scheduler's own target resolver (a bare platform names its home channel)."""
    from bots.live_delivery import _bot_chat_tip
    from cron.scheduler_delivery import BOT_CHAT_PLATFORM as bot_chat_platform

    fell_back = False
    for target in targets:
        if target["platform"] != bot_chat_platform or _bot_chat_tip(_target_home(target["chat_id"] or "")):
            yield target
            continue
        logger.warning("Job '%s': profile '%s' has no Bot Chat (a routine never creates one); "
                       "delivering this run as an ordinary run instead", job.get("id", "?"),
                       target["chat_id"] or "(own)")
        if not fell_back:
            fell_back = True
            fallback = _fallback(job, resolve)
            if all(t["platform"] != fallback["platform"] for t in targets):
                yield fallback
