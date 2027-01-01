"""What an app event means for Hermes: read a watched account now, or tell a chat what it asked to hear.

For a watched account the event is only the sign that something changed. The account is then read through its
feed, like at any other check, so an event and a poll give the same item, also when the event holds only ids, and
the event's own text goes nowhere. An event for anything else comes from a trigger the user set up in a chat.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable

from agent.memory_provider import spawn_context_thread
from agent.runtime_scope import bind_profile_scope
from awareness import asked, consent, store, triggers
from awareness.event_text import short
from cron import jobs
from gateway.app_events import AppEvent, AppItem, AppItems, AppMissed, AppNotice
from hermes_constants import get_hermes_home
from hermes_time import now as hermes_now

if TYPE_CHECKING:
    from gateway.session import SessionSource

logger = logging.getLogger(__name__)

_SORTS_FOR_EVENTS = 24  # of the day's sorts; after them the 5-minute checks gather what events announce
_NOTICES = {
    "sign_in_expired": "The sign-in to this account expired, so Hermes hears nothing from it until the user signs in"
                       " again with `hermes connectors connect {app} --reconnect`.",
    "trigger_stopped": "The app stopped reporting this, so Hermes will not hear about it any more.",
    "access_removed": "Hermes no longer has access to this account, so it hears nothing from it.",
}


def _when(at: str) -> float:
    try:
        return datetime.fromisoformat(at).timestamp()
    except ValueError:
        return time.time()


class _Batch:
    """One hand-over sorted into what it asks for, before anything is written."""

    def __init__(self, source_of: Callable[[str], SessionSource | None]) -> None:
        self.source_of = source_of
        self.watched = {account.key: account for account in consent.watched()}
        self.made = {row["id"]: row for row in store.triggers()}
        self.changed: set[str] = set()
        self.reread: set[str] = set()
        self.lost: dict[str, str] = {}
        self.stopped: set[str] = set()
        self.unwanted: set[str] = set()
        self.asked: list[tuple[dict[str, str], tuple[Any, ...]]] = []

    def add(self, item: AppItem) -> None:
        if isinstance(item, AppEvent):
            self._event(item)
        elif isinstance(item, AppNotice):
            self._notice(item)
        elif isinstance(item, AppMissed):
            self.reread.update(self.watched)

    def _event(self, event: AppEvent) -> None:
        row = self.made.get(event.trigger.id)
        if row is None and event.trigger.what != triggers.WHAT:
            self.asked.append(self._told(event.session_key, event.event_id or event.id, event.app, event.trigger.what, {
                "account": event.account, **short(event.event), "trigger_id": event.trigger.id,
                **({"message_id": str(event.event.get("message_id") or event.item)} if event.app == "gmail" else {}),
                "could_not_check": ", ".join(part.field for part in event.not_checked)}, event.data_use, event.at))
            return
        # Not one this home kept: a write that was cut off. Reading too many accounts does no harm.
        keys = {row["account"]} if row else {a.key for a in self.watched.values() if a.app == event.app}
        self.changed |= keys & self.watched.keys()
        if not keys & self.watched.keys():
            logger.debug("app event %s is for an account nobody watches: dropped", event.id)
            self.unwanted.add(event.trigger.id)

    def _notice(self, notice: AppNotice) -> None:
        ours = [self.made[i] for i in notice.trigger_ids if i in self.made]
        for key in {row["account"] for row in ours} & self.watched.keys():
            self.reread.add(key)
            if notice.notice in ("sign_in_expired", "access_removed"):
                self.lost[key] = f"Run `hermes connectors connect {notice.app} --reconnect` to sign in to {notice.app}."
        if notice.notice == "trigger_stopped":
            self.stopped.update(row["id"] for row in ours)
        text = _NOTICES.get(notice.notice)
        if text and len(ours) < len(notice.trigger_ids):
            for session_key in notice.session_keys or (None,):
                self.asked.append(self._told(session_key, notice.id, notice.app, "to hear from this account", {
                    "account": notice.account, "event": text.format(app=notice.app)}, (), notice.at))

    def _told(self, session_key: str | None, item_id: str, app: str, what: str, summary: dict[str, str],
              data_use: tuple[str, ...], at: str) -> tuple[dict[str, str], tuple[Any, ...]]:
        chat = asked.chat_of(self.source_of(session_key) if session_key else None)
        return chat, (asked.chat_key(chat), item_id, app, what[:300], summary, data_use, _when(at))


def save(waiting: AppItems, source_of: Callable[[str], SessionSource | None]) -> list[str]:
    """Keep what *waiting* asks for and return the jobs to run now. An error means that nothing may be confirmed.
    *source_of* gives the chat behind a session key, None when the gateway does not know it.
    Runs outside a turn, so it binds the home the items are for."""
    with bind_profile_scope(waiting.home or get_hermes_home(), hydrate_secrets=False):
        with jobs._jobs_lock():  # turning an account off takes it too, so nothing is kept of one just turned off
            batch = _Batch(source_of)
            for item in waiting.items:
                try:
                    batch.add(item)
                except (TypeError, ValueError, AttributeError, KeyError):
                    logger.exception("app item %s could not be read and is dropped", item.id)
            run = _write(batch)
        if batch.unwanted:
            spawn_context_thread(triggers.drop_unwanted, name="app-trigger-cleanup").start()
        return run


def _write(batch: _Batch) -> list[str]:
    run: list[str] = []
    for key, error in batch.lost.items():
        store.note_access_lost(key, error)
        store.distrust_events(key)
    for trigger_id in batch.stopped:
        store.distrust_events(batch.made[trigger_id]["account"])
        store.drop_trigger(trigger_id)
    for trigger_id in batch.unwanted:
        store.save_trigger(trigger_id, "", wanted=False)
    if batch.reread:
        store.mark_due(batch.reread)
    if batch.changed:
        store.mark_due(batch.changed, event=True)
    if (batch.changed or batch.reread) and (job := consent.find_job()):
        if sum(store.runs("sort", hermes_now().date().isoformat()).values()) < _SORTS_FOR_EVENTS:
            run.append(job["id"])
    if batch.asked:
        store.save_asked(row for _, row in batch.asked)
        chats = {row[0]: chat for chat, row in batch.asked}
        run += [asked.ensure_job(chat) for chat in chats.values()]
    return run
