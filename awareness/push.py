"""Pushed changes: the Portal's watched-account events, fed into the same queue as pulled ones.

When the connector gateway has event push (hermes-portal #2566), ``hermes connectors watch <app> on`` also
asks the gateway to watch the account (``PUT /v1/connectors/accounts/{id}/watch``), and a watcher tick first
reads the events it collected (``GET /v1/connectors/events?cursor=&wait=``, a long-poll, the
caller's own events only). Each event becomes the item shape the pull watcher reads, so it goes
through the same filter, summary and provider-id dedupe: a pushed message the pull later lists is
the same queue row, queued once. Nothing here starts a turn; queued rows wait for triage and the
wake rationing like any pulled change.

A gateway without event push answers 404 and the watcher keeps pulling, silently. The events
cursor is per profile (``awareness_cursors``), saved only after the events' rows are committed.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Callable, Mapping, Optional

from awareness.consent import WatchAccount, watched_accounts
from awareness.filters import FILTERS, TickContext
from awareness.pull import item_key, summarize
from awareness.queue import Change, ChangeSource, commit_tick, read_cursor, read_state, write_state
from awareness.watchers import DEFINITIONS
from cron.builtin_jobs import check_run
from hermes_time import now as _hermes_now

__all__ = ["EVENTS_CURSOR", "ingest_events", "mirror_watch"]

logger = logging.getLogger(__name__)

# The awareness_cursors key of the profile's events cursor (no account is called this).
EVENTS_CURSOR = "portal:events"
# One long-poll per this many seconds per profile: every watched account's tick may ask, one waits.
_READ_EVERY = timedelta(seconds=60)
_LAST_READ = "portal_events_last_read"
_WAIT_SECONDS = 25
_MAX_PAGES = 5


def _gmail(data: Mapping[str, Any]) -> Optional[dict]:
    """Gmail's new-message trigger carries the fetch-emails shape (messageId, sender, subject...)."""
    item_id = data.get("messageId") or data.get("message_id") or data.get("id")
    return {**data, "id": str(item_id)} if item_id else None


def _calendar(data: Mapping[str, Any]) -> Optional[dict]:
    """A calendar trigger carries the event; one queue row per revision, as the pull keys it."""
    nested = data.get("event")
    event: Mapping[str, Any] = nested if isinstance(nested, Mapping) else data
    return dict(event) if event.get("id") and event.get("updated") else None


def _slack(data: Mapping[str, Any]) -> Optional[dict]:
    """The direct-message trigger: the pull's search-match shape, keyed channel:ts like the pull."""
    channel, ts = data.get("channel"), data.get("ts")
    if not channel or not ts:
        return None
    channel_id = channel.get("id") if isinstance(channel, Mapping) else channel
    return {"ts": str(ts), "channel": {"id": str(channel_id), "is_im": True}, "user": data.get("user"),
            "username": data.get("user_name") or data.get("username"), "text": data.get("text")}


_SHAPES: Mapping[str, Callable[[Mapping[str, Any]], Optional[dict]]] = {
    "gmail": _gmail, "googlecalendar": _calendar, "slack": _slack,
}


def _client() -> Any:
    from tools.connectors.managed import managed_client

    return managed_client(creates_guest=False)


def mirror_watch(account: WatchAccount, on: bool) -> Optional[str]:
    """Tell the Portal the user's watch choice for an id-keyed hosted account. Returns how the
    gateway will push (``"webhook"``/``"poll"``) when it now watches, else None: no event push
    there (404), no push triggers for this app (409), or not signed in. Pulling covers all of those."""
    from tools.connectors.gateway.errors import ToolGatewayError

    if account.app is None or not account.connection_id:
        return None
    try:
        response = _client().watch_account(account.connection_id, on=on)
    except ToolGatewayError as exc:
        logger.debug("awareness: gateway watch %s for %s: %s", "on" if on else "off", account.key, exc)
        return None
    if not (on and response["watched"]):
        return None
    return ",".join(sorted({str(t["type"]) for t in response["triggers"]})) or None


def _due(now_iso: str) -> bool:
    from datetime import datetime

    last = read_state(_LAST_READ)
    return last is None or datetime.fromisoformat(now_iso) - datetime.fromisoformat(last[0]) >= _READ_EVERY


def _commit(events: list[dict[str, Any]], running: frozenset[str]) -> int:
    """Queue the events' items under their watched accounts whose watcher is running (a paused or
    removed watcher's account takes nothing, as its own pull would not); returns how many rows were new."""
    watched = {a.key: a for a in watched_accounts() if a.key in running}
    now = _hermes_now()
    by_account: dict[str, dict[str, Change]] = {}
    for event in events:
        app, data = str(event["connector"]), event.get("data")
        key = f"{app}@{event['connectionId']}"
        shape = _SHAPES.get(app)
        if key not in watched or shape is None or not isinstance(data, Mapping):
            continue  # not (or no longer) watched, or nothing to shape: the pull reads it
        item = shape(data)
        definition = DEFINITIONS[app]
        item_id = item_key(definition, item) if item else None
        if item is None or item_id is None:
            continue
        summary = summarize(definition, item)
        if "dmarc_pass" in definition.summary and not summary.get("dmarc_pass"):
            # No DMARC pass in the pushed shape (Gmail's push carries no Authentication-Results):
            # queued now, the item would be triaged without the verdict an important sender needs,
            # and the pull, which reads it, would skip the id as already queued. The pull queues it.
            continue
        ctx = TickContext(now=now, window_days=definition.window_days, cursor=read_cursor(key))
        kind = FILTERS[app](item, ctx)
        if kind:
            by_account.setdefault(key, {})[item_id] = Change(app=app, item_id=item_id, kind=kind, summary=summary)
    return sum(commit_tick(key, list(changes.values()), None, source=ChangeSource.push)
               for key, changes in by_account.items())


def ingest_events(running: frozenset[str], *, wait: int = _WAIT_SECONDS) -> int:
    """Read the Portal's events since the profile's cursor and queue those of the ``running``
    watchers' accounts; returns rows queued. A no-op without an id-keyed hosted watch, within a
    minute of the last read, or when the gateway has no event push. Stops (``check_run``) before each
    read and before anything is committed, like the pull."""
    from tools.connectors.gateway.errors import GatewayUnavailable, ToolGatewayError

    if not any(a.app and a.connection_id for a in watched_accounts()):
        return 0
    now_iso = _hermes_now().isoformat()
    if not _due(now_iso):
        return 0
    write_state(_LAST_READ, now_iso)
    cursor = read_cursor(EVENTS_CURSOR) or "0"
    queued = 0
    client = _client()
    for page in range(_MAX_PAGES):
        check_run()
        try:
            response = client.events(cursor, wait=wait if page == 0 else 0)
        except GatewayUnavailable as exc:
            if exc.status != 404:
                logger.info("awareness: Portal events unavailable: %s", exc)
            return queued  # 404: this gateway has no event push; the pull covers everything
        except ToolGatewayError as exc:
            logger.info("awareness: Portal events read failed: %s", exc)
            return queued
        check_run()
        queued += _commit(list(response["events"]), running)
        if response["cursor"] == cursor:
            break
        cursor = str(response["cursor"])
        commit_tick(EVENTS_CURSOR, [], cursor)  # after the rows: a crash re-reads, never skips
        if not response["events"]:
            break
    return queued
