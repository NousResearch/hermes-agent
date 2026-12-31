"""For tests: gives the chat that a trigger names one turn with everything that waits for it."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING

from gateway.app_events import AppEvent, AppItems

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

logger = logging.getLogger(__name__)

WAKE_PRODUCER = "app-event"


async def wake_chats(runner: GatewayRunner, waiting: AppItems) -> bool:
    """True when every chat has its turn, or can never have one. An event without a chat, and a notice, is logged."""
    chats: dict[str, list[AppEvent]] = {}
    for item in waiting.items:
        if isinstance(item, AppEvent) and item.session_key is not None:
            chats.setdefault(item.session_key, []).append(item)
        else:
            logger.info("app item without a chat on this machine: %s %s", type(item).__name__, item.id)
    return all([await _wake(runner, session_key, events) for session_key, events in chats.items()])


async def _wake(runner: GatewayRunner, session_key: str, events: list[AppEvent]) -> bool:
    from gateway.session_automation import admit_route_wake, route_wake_identity
    from gateway.session_identity import replace_source
    from gateway.session_local_recovery import LocalSessionGone, restore_completion_route
    from gateway.wake import _local_receipt
    from persistence.core.errors import AuthorityRefusal

    if isinstance(restore_completion_route(runner, session_key), LocalSessionGone):
        logger.info("%d app events are for a chat that was deleted", len(events))
        return True
    entry = await asyncio.to_thread(runner.session_store.lookup_by_session_key, session_key)
    restored = runner._restored_source(entry) if entry is not None else None
    adapter = runner._adapter_for_source(restored) if restored is not None else None
    if restored is None or adapter is None:
        return False
    source = replace_source(restored)
    identities = {route_wake_identity(runner, source, WAKE_PRODUCER, event.id): event for event in events}
    admitted = await asyncio.to_thread(_admitted_identities, runner, session_key)
    events = [event for identity, event in identities.items() if identity not in admitted]
    if not events:
        return True  # queued before a crash, which came before the inbox noted it
    summary = f"{_count(events)}: {'; '.join(_asked(events))}"
    try:
        return await admit_route_wake(
            runner, adapter, source, _wake_text(events), WAKE_PRODUCER,
            {**_local_receipt(source, summary), "automation_identities": sorted(identities.keys() - admitted),
             "data_use": sorted({promise for event in events for promise in event.data_use})},
            request_id=events[0].id)
    except LocalSessionGone:
        logger.info("%d app events are for a chat that was deleted", len(events))
        return True
    except AuthorityRefusal as exc:
        logger.info("app events for a chat wait: %s", exc.reason)
        return False


def _admitted_identities(runner: GatewayRunner, session_key: str) -> set[str]:
    from gateway.session_authorities import active_authority
    from gateway.session_detached import route_entry
    from gateway.session_persistence import authority_persistence
    from session_rules.automation import automation_descriptor

    authority = active_authority(runner)
    entry = route_entry(authority, session_key) if authority is not None else None
    if authority is None or entry is None:
        return set()
    rows = authority_persistence(authority).admissions.list(
        session_id=authority.logical_owner(entry.session_id), pending_only=False)
    return {identity for row in rows for identity in automation_descriptor(row.payload).get("identities") or ()}


def _count(events: list[AppEvent]) -> str:
    return "1 event" if len(events) == 1 else f"{len(events)} events"


def _asked(events: list[AppEvent]) -> list[str]:
    return list(dict.fromkeys(f"{event.app}: {event.trigger.what}" for event in events))


def _wake_text(events: list[AppEvent]) -> str:
    from agent.tool_dispatch_helpers import _maybe_wrap_untrusted

    return "\n".join([
        f"[App events] {_count(events)} arrived for triggers of this chat:",
        *(f"- {line}" for line in _asked(events)),
        "",
        "Nobody is waiting for a reply. Do what the user asked for when the trigger was set up. If nothing here needs "
        "that, answer exactly [SILENT].",
        "",
        _maybe_wrap_untrusted("app_events", "\n\n".join(map(_event_text, events)))])


def _event_text(event: AppEvent) -> str:
    about = [f"trigger {event.trigger.id}", event.app, f"account {event.account}", f"item {event.item}", event.at]
    if event.not_checked:
        about.append("the filter could not judge " + ", ".join(part.field for part in event.not_checked))
    if event.left_out:
        about.append("left out: " + ", ".join(event.left_out))
    return f"{' | '.join(about)}\n{json.dumps(event.event, ensure_ascii=False)}"
