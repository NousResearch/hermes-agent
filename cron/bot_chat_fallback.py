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

__all__ = ["fallback_deliver", "with_existing_bot_chats"]


def _target_home(chat_id: str) -> Path:
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home

    return (get_profile_dir(chat_id) if chat_id else get_hermes_home()).resolve()


def _fallback(job: dict, resolve: Callable[..., Optional[dict]]) -> Optional[dict]:
    """The Inbox (``cron.inbox.target_for``: only when this fire has a run session to file, else the
    chat that created the job), or the first home channel when no Inbox client reads this profile."""
    return resolve(job, fallback_deliver(job, resolve))


def fallback_deliver(job: dict, resolve: Callable[..., Optional[dict]]) -> str:
    """The ``deliver`` token of ``_fallback``'s destination: the first home channel when no Inbox
    client reads this profile and it has one, else ``inbox`` (which resolves to this fire's run
    session, or the chat that created the job)."""
    from awareness.session import resolve_target
    from cron.inbox import INBOX_PLATFORM
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope())
    try:
        platform = resolve_target(store).platform
    finally:
        store.close()
    return platform if platform and resolve(job, platform) else INBOX_PLATFORM


def _key(target: dict) -> tuple:
    return target["platform"], target.get("chat_id") or "", target.get("thread_id")


def with_existing_bot_chats(job: dict, targets: Sequence[dict],
                            resolve: Callable[..., Optional[dict]]) -> Iterator[dict]:
    """``targets`` with each ``bot-chat`` target whose profile has no canonical chat replaced by the
    run's ordinary destination (once, however many such targets). Applied where the targets are
    resolved, before the gateway handoff reads them, so sending and the handoff see the same list. ``resolve(job, platform)`` is the
    scheduler's own target resolver (a bare platform names its home channel)."""
    from cron.scheduler_delivery import BOT_CHAT_PLATFORM as bot_chat_platform

    fell_back = False
    for target in targets:
        if target["platform"] != bot_chat_platform:
            yield target
            continue
        from bots.live_delivery import _bot_chat_tip  # only a bot-chat target reads the registry
        if _bot_chat_tip(_target_home(target["chat_id"] or "")):
            yield target
            continue
        logger.warning("Job '%s': profile '%s' has no Bot Chat (a routine never creates one); "
                       "delivering this run as an ordinary run instead", job.get("id", "?"),
                       target["chat_id"] or "(own)")
        if not fell_back:
            fell_back = True
            fallback = _fallback(job, resolve)
            if fallback is not None and all(_key(t) != _key(fallback) for t in targets):
                yield fallback
