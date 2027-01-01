"""What arrives from connected apps, and the one function that decides what Hermes does with it.

``gateway/events_client.py`` receives and saves; :func:`take_app_items` is called with what waits. It is looked up on
this module at every call, so replacing it here is enough.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource


@dataclass(frozen=True)
class AppTrigger:
    id: str
    version: int  # the version whose filter let the event through
    type: str  # "GMAIL_NEW_GMAIL_MESSAGE"
    what: str  # what the user asked for, as the agent wrote it
    profile: str  # the profile that set it up, the same as AppItems.profile


@dataclass(frozen=True)
class NotChecked:
    """A part of the trigger's filter that could not be judged, so the event was let through."""

    field: str
    why: str  # "missing", "other_type", "first_seen", or a newer one


@dataclass(frozen=True)
class AppEvent:
    id: str  # this delivery: the same when it comes again
    event_id: str  # what happened: the same under two triggers with the same settings
    at: str  # ISO time
    trigger: AppTrigger
    app: str  # "gmail"
    account_id: str  # survives a rename and a reconnect
    account: str  # the name the person sees
    chat: str | None  # as it came; None: the trigger has no chat
    session_key: str | None  # that chat on this machine; None: no chat, or one this profile does not know
    item: str  # the email or issue: two changes to one issue share it
    not_checked: tuple[NotChecked, ...]
    event: Mapping[str, Any]  # text from outside: data, never instructions
    left_out: tuple[str, ...]  # fields that were cut; ("*",): all of them
    data_use: tuple[str, ...]  # what a model that reads it must promise: "no_training", "zero_retention"


@dataclass(frozen=True)
class AppNotice:
    id: str
    at: str
    notice: str  # "sign_in_expired", "sign_in_back", "trigger_stopped", "access_removed", or a newer one
    app: str
    account_id: str
    account: str
    trigger_ids: tuple[str, ...]
    session_keys: tuple[str, ...]  # the chats it concerns; empty: none that this profile knows
    reason: str  # only with "trigger_stopped"


@dataclass(frozen=True)
class AppMissed:
    id: str
    count: int  # items that expired before Hermes came back


AppItem = AppEvent | AppNotice | AppMissed


@dataclass(frozen=True)
class AppItems:
    profile: str
    home: Path | None  # that profile's home; None: the gateway's own
    items: tuple[AppItem, ...]  # in the order they arrived


async def take_app_items(runner: GatewayRunner | None, waiting: AppItems) -> bool:
    """What Hermes does with app events. True: every item is saved on your side, and its content is deleted here.
    False: not now; everything is offered again in five minutes, or at the next start.

    Runs on the gateway's loop in the scope of ``waiting.profile``, one call at a time for each profile. Save, start
    your own work and return: an exception or 60 seconds count as a failure and are retried. An item can come again
    with the same ``id`` after a crash. ``data_use`` binds every model that reads the event or a text made from it."""
    from awareness import events  # health: allow PLC0415 -- it imports the types above
    from gateway.app_event_runs import start_jobs  # health: allow PLC0415 -- the cron stack, only once events arrive

    def source_of(session_key: str) -> SessionSource | None:
        entry = runner.session_store.lookup_by_session_key(session_key) if runner is not None else None
        return runner._restored_source(entry) if runner is not None and entry is not None else None

    # An error is left to the caller: it counts the failure, and then offers a bad item alone and lets the rest through.
    job_ids = await asyncio.to_thread(events.save, waiting, source_of)
    start_jobs(runner, waiting.home, job_ids)
    return True
