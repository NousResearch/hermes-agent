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

import hashlib
import logging
import threading
import time
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, Callable, Iterator, Mapping, Optional

from awareness.consent import WatchAccount, watched_accounts
from awareness.filters import FILTERS, TickContext, calendar_at_commit
from awareness.pull import (WatcherBroken, account_reader, current_watch, detail_arguments, event_revision, item_key, settled,
                            summarize)
from awareness.queue import (Change, ChangeSource, EventRevision, advance_cursor, claim_interval, commit_tick, delete_state,
                             known_item_ids, read_cursor, read_state, state_keys, watch_generation, write_state)
from awareness.watchers import DEFINITIONS, path_get
from cron.builtin_jobs import check_run
from hermes_time import now as _hermes_now

__all__ = [
    "CLEANUP_PENDING",
    "EVENTS_CURSOR",
    "UNCONFIRMED",
    "WITHDRAWN",
    "cancel_withdrawal",
    "ensure_mirrored",
    "forget_mirror",
    "ingest_events",
    "mirror_watch",
    "outstanding",
    "owe_withdrawal",
    "pending_withdrawals",
    "retry_withdrawals",
    "withdraw_owed",
    "withdraw_watch",
]

logger = logging.getLogger(__name__)

# The awareness_cursors key of the profile's events cursor (no account is called this).
EVENTS_CURSOR = "portal:events"
# One long-poll per this many seconds per profile: every watched account's tick may ask, one waits.
_READ_EVERY = timedelta(seconds=60)
_LAST_READ = "portal_events_last_read"
_WAIT_SECONDS = 25
_MAX_PAGES = 5


def _gmail_id(data: Mapping[str, Any]) -> Optional[str]:
    """``GMAIL_NEW_GMAIL_MESSAGE``: ``id`` is the Gmail message id the pull keys rows by (``messageId`` /
    ``message_id`` name it too, but only as a fallback)."""
    item_id = data.get("id") or data.get("messageId") or data.get("message_id")
    return str(item_id) if item_id else None


def _listed_gmail(data: Mapping[str, Any], item_id: str) -> dict:
    """What the pull's history listing would carry for the message (id, labels, thread), from the push:
    its labels may settle that the filter drops it (spam, trash, a draft) without a detail read."""
    labels, thread = data.get("labelIds", data.get("label_ids")), data.get("threadId", data.get("thread_id"))
    return {"id": item_id, **({"labelIds": labels} if isinstance(labels, list) else {}),
            **({"threadId": str(thread)} if thread else {})}


# One read per pushed Gmail message or Calendar delivery, at most this many (and for at most this
# long) per events read, shared by every account: the rest wait for the pull, whose own tick (right
# after, in the same watcher run) is never starved of its time or its own detail budget.
_MAX_PUSH_READS = 20
_PUSH_READS_SECONDS = 60.0
_REVISION_READ = ("GOOGLECALENDAR_EVENTS_GET", "calendar_id", "event_id")


def _calendar(data: Mapping[str, Any]) -> Optional[dict]:
    """A delivery already carrying the full event resource (``id`` + ``updated``), else None: the
    Calendar triggers send only part of it (created: ``start_time``; updated: ``updated_at`` and the
    changed fields; cancelled: ``cancelled_at``), so :class:`_Reads` reads the event."""
    nested = data.get("event")
    event: Mapping[str, Any] = nested if isinstance(nested, Mapping) else data
    return dict(event) if event.get("id") and event.get("updated") else None


class _Reads:
    """The items pushed deliveries are about, read through the watcher's own read-only path for the
    consented account (``pull.account_reader``: its connection resolved and pinned, every read confirmed
    to address it), so a pushed row is the pulled one exactly. A failed or skipped read queues nothing:
    the pull's next tick reads it. One budget (``_MAX_PUSH_READS`` reads, ``_PUSH_READS_SECONDS``) per
    events read, across its pages and accounts. Every read first rechecks that the account still takes
    pushed changes (``_committable``): a watch paused or stopped, or its app turned off, while this tick
    reads (any watcher's tick reads every account's events) has nothing more fetched for it.

    Gmail: the push names a message; its detail (headers for the sender check, text, labels) is read by
    that id, never taken from the delivery, exactly as the pull reads it. Calendar: a partial delivery's
    event is read (``<id>:<updated>``, real start/end and status for the filter's window and cancellation)."""

    def __init__(self, running: frozenset[str]) -> None:
        self.running = running
        # Which watch of each account this events read serves, read before its first poll: a stop, or a
        # stop and a new watch, landing while it polls or reads takes nothing of it (``current_watch``).
        self.generations = {key: watch_generation(key) for key in running}
        self.left = _MAX_PUSH_READS
        self.deadline = time.monotonic() + _PUSH_READS_SECONDS
        self._readers: dict[str, Optional[Callable[[str, Mapping[str, Any]], Any]]] = {}

    def _read(self, account: WatchAccount, tool: str, arguments: Mapping[str, Any]) -> Any:
        """One read, or None: the budget is spent, or the account or the read failed (logged)."""
        if self.left <= 0 or time.monotonic() > self.deadline:
            return None
        reader = self._readers.get(account.key)
        if reader is None and account.key in self._readers:
            return None  # the account could not be resolved this run: no read spent on it again
        check_run()
        if account.key not in _committable(self.running) or watch_generation(account.key) != self.generations.get(account.key):
            return None  # paused, stopped (and maybe watched again) or turned off since: nothing more is read
        self.left -= 1
        try:
            if reader is None:
                self._readers[account.key] = None
                reader = account_reader(account, self.generations.get(account.key))[1]
                self._readers[account.key] = reader
            return reader(tool, arguments)
        except WatcherBroken as exc:
            logger.info("awareness: pushed %s change left to the pull: %s", account.key, exc)
            return None

    def calendar(self, account: WatchAccount, data: Mapping[str, Any]) -> Optional[dict]:
        if (full := _calendar(data)) is not None:
            return full
        event_id = data.get("event_id") or data.get("id")
        if not event_id:
            return None
        tool, calendar_arg, event_arg = _REVISION_READ
        response = self._read(account, tool, {calendar_arg: str(data.get("calendar_id") or "primary"),
                                              event_arg: str(event_id)})
        event = path_get(response, ()) if response is not None else None
        return dict(event) if isinstance(event, Mapping) and event.get("id") and event.get("updated") else None

    def gmail(self, account: WatchAccount, data: Mapping[str, Any]) -> Optional[dict]:
        """The pushed message as the pull would hold it after its detail read, or None (left to the pull).
        One already queued costs no read; one whose pushed labels settle that the filter drops it is
        returned unread (dropped exactly as after the read)."""
        definition = DEFINITIONS["gmail"]
        item_id = _gmail_id(data)
        if item_id is None or definition.detail is None:
            return None
        listed = _listed_gmail(data, item_id)
        if settled(definition, listed):
            return listed
        if known_item_ids(account.key, [item_id]):
            return None  # already queued (pushed or pulled): the row exists
        response = self._read(account, definition.detail.tool, detail_arguments(definition, item_id))
        body = path_get(response, ()) if response is not None else None
        if not isinstance(body, Mapping):
            return None
        read_id = item_key(definition, body)
        if read_id is not None and read_id != item_id:
            logger.info("awareness: pushed Gmail message %s read back as %s; left to the pull", item_id, read_id)
            return None
        return {**listed, **body, "id": item_id}


def _slack(data: Mapping[str, Any]) -> Optional[dict]:
    """The direct-message trigger: the pull's search-match shape, keyed channel:ts like the pull.
    ``channel`` is the DM channel's id (a string); ``channel_type`` says it is a DM (``im``)."""
    channel, ts = data.get("channel"), data.get("ts")
    if not channel or not ts:
        return None
    channel_id = channel.get("id") if isinstance(channel, Mapping) else channel
    kind = str(data.get("channel_type") or "im")
    return {"ts": str(ts), "channel": {"id": str(channel_id), "is_im": kind == "im", "is_mpim": kind == "mpim"},
            "user": data.get("user"), "username": data.get("user_name") or data.get("username"),
            "text": data.get("text")}


# The apps the Portal pushes: a Gmail or Calendar item is read (``_Reads``); a Slack DM is the delivery.
_PUSHED = frozenset({"gmail", "googlecalendar", "slack"})


def _client() -> Any:
    from tools.connectors.managed import managed_client

    return managed_client(creates_guest=False)


def _mirrored_key(key: str) -> str:
    return f"portal_watch:{key}"


# What a PUT answered that is not a watch, and when it is worth asking again (None: not until the user
# chooses to watch again). Polling covers the account in every case; push is never claimed.
_NOT_WATCHED_RETRY: dict[str, Optional[timedelta]] = {
    "watch_busy": timedelta(seconds=30),  # clearing the account's old triggers: its Retry-After, else 30 s
    "watch_unsupported": timedelta(days=1),  # no push triggers for this app
    "connection_inactive": None,  # retired at the Portal (a reconnect): only the user's new watch
    "watch_conflict": None,  # a trigger the gateway did not create is on the account
    "connector_not_allowed": None,
}
_OFF_RETRY = timedelta(hours=1)  # 404: event push is off on this gateway, or the route is new
_MAX_NAMED_WAIT = timedelta(hours=1)  # a Retry-After past this is read as this (the Portal names <= 15 min)


def _named_wait(exc: Exception) -> Optional[timedelta]:
    seconds = getattr(exc, "retry_after", None)
    if not isinstance(seconds, (int, float)) or seconds < 0:
        return None
    return min(timedelta(seconds=seconds), _MAX_NAMED_WAIT)


def mirror_watch(account: WatchAccount, on: bool) -> Optional[str]:
    """Tell the Portal the user's watch choice for an id-keyed hosted account. Returns how the
    gateway will push (``"webhook"``/``"poll"``) only when it answered that it now watches, else None
    and the account stays covered by its pull alone: push off (404, offered again hourly), the
    Portal busy clearing old triggers (409 ``watch_busy``, offered again after its wait), no push for
    the app, a retired connection (409 ``connection_inactive``: a reconnect needs the user's new
    watch), a foreign trigger on the account (409 ``watch_conflict``), or not signed in. When it is
    offered again is kept per account (:func:`ensure_mirrored`). Turning a watch off is
    :func:`withdraw_watch`, which keeps retrying until the Portal confirms.

    The request runs outside ``watch_change_lock`` (it can take seconds), so its intent is saved
    first, under the lock (a stop meanwhile then owes the Portal an unwatch), and its answer is
    reconciled under the lock with the consent as it is then: a watch the user stopped while the
    PUT was in flight is withdrawn, never recorded as pushed.

    Every request about one connection (this PUT, an unwatch's DELETE) is sent by one owner at a time,
    across processes (:func:`_portal_owner`), and each re-reads the saved choice right before it goes:
    the Portal sees them in the order of the choices, so an older stop's DELETE can never land after a
    newer watch's PUT, nor the reverse. The intent is saved only once this request is the owner: the
    in-flight mark and the marker are per connection, so an earlier request's answer settling them
    must never erase the intent of one still waiting its turn (nothing is sent before then)."""
    from awareness.consent import watch_change_lock

    if not on:
        withdraw_watch(account)
        return None
    if account.app not in _PUSHED or not account.connection_id:
        return None  # the Portal pushes only these apps' changes; any other is pulled or checked in on
    with _portal_owner(account.connection_id):
        with watch_change_lock():
            if not _consented(account):
                return None  # stopped before (or while) this waited its turn: nothing is sent
            prior = read_state(_mirrored_key(account.key))
            write_state(_mirrored_key(account.key), _MAYBE)  # may reach the gateway from here on
            # Durable until reconciled (a crash included): it keeps the retry job alive (``outstanding``),
            # and a retry finding it no longer consented owes the unwatch (``retry_withdrawals``).
            write_state(_IN_FLIGHT + account.connection_id, account.key)
        mode, taken = _put_watch(account)
        return _reconcile_watch(account, prior, mode, taken)


def _reconcile_watch(account: WatchAccount, prior: Optional[tuple], mode: Optional[str], taken: bool) -> Optional[str]:
    """Settle a watch request's answer against the saved choice as it is now (under the Portal owner)."""
    from awareness.consent import watch_change_lock

    connection_id = str(account.connection_id)
    with watch_change_lock():
        if _consented(account):
            if mode:
                write_state(_mirrored_key(account.key), mode)
            elif not taken:  # a definite "not watched": nothing reached the Portal to undo
                _restore(_mirrored_key(account.key), prior)
            delete_state(_IN_FLIGHT + connection_id)
            return mode
        # Stopped while the request was in flight: the stop found the intent and owes the unwatch;
        # an answer that arrived after the stop's own DELETE owes it again. Owed before the in-flight
        # mark goes, so the retry job always has one of them to keep it alive.
        owed = taken or mode is not None
        if owed:
            delete_state(_mirrored_key(account.key))
            write_state(_WITHDRAW + connection_id, account.key)
        delete_state(_IN_FLIGHT + connection_id)
    if owed and _withdraw(connection_id) == UNCONFIRMED:
        _keep_retrying()
    _retire_if_settled()  # this answer may have been the last thing the stopped watch waited on
    return None


_PORTAL_WAIT_SECONDS = 300.0  # longer than one watch request with its retries
_PORTAL_HOLDERS: dict[str, threading.local] = {}
_PORTAL_HOLDERS_GUARD = threading.Lock()


@contextmanager
def _portal_owner(connection_id: str) -> Iterator[None]:
    """Held while one request about ``connection_id`` is decided, sent and settled: a file lock per
    connection beside the profile (every process of it), re-entrant in one thread. Taken before
    ``watch_change_lock``, never while holding it."""
    from hermes_cli.auth import _file_lock  # health: allow PLC0415 -- the auth module is heavy; only Portal requests need it
    from hermes_constants import get_hermes_home

    name = hashlib.sha256(connection_id.encode("utf-8")).hexdigest()[:24]
    with _PORTAL_HOLDERS_GUARD:
        holder = _PORTAL_HOLDERS.setdefault(name, threading.local())
    with _file_lock(get_hermes_home() / "awareness-portal" / f"{name}.lock", holder, _PORTAL_WAIT_SECONDS,
                    "Timed out waiting for another Nous Portal watch request to finish"):
        yield


def _retire_if_settled() -> None:
    """Remove the shared awareness jobs once nothing is watched and nothing is owed to the Portal: the
    last outstanding request or unwatch to settle retires them, whichever path settled it."""
    from awareness.consent import watch_change_lock, watched_accounts

    with watch_change_lock():
        if watched_accounts() or outstanding():
            return
        from awareness.pipeline import remove_pipeline_jobs  # health: allow PLC0415 -- awareness.pipeline imports this module

        remove_pipeline_jobs()


_IN_FLIGHT = "portal_watch_inflight:"  # a watch request sent, its answer not yet reconciled


def outstanding() -> bool:
    """A watch request not yet reconciled or an unwatch not yet confirmed: the Awareness tick stays
    (and is recreated) until both settle, also after a restart (both are stored)."""
    return bool(pending_withdrawals() or state_keys(_IN_FLIGHT))


def _keep_retrying() -> None:
    """The job that retries what is outstanding, created when missing (the last stop may have removed it)."""
    from awareness.pipeline import ensure_retry_job  # health: allow PLC0415 -- awareness.pipeline imports this module

    ensure_retry_job()


def _consented(account: WatchAccount) -> bool:
    return any(a.key == account.key for a in watched_accounts())


def _restore(key: str, prior: Optional[tuple]) -> None:
    if prior is None:
        delete_state(key)
    else:
        write_state(key, prior[0])


def _put_watch(account: WatchAccount) -> tuple[Optional[str], bool]:
    """``(push mode or None, whether the gateway may hold the watch)`` for one PUT; records when to
    offer the watch again."""
    from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError

    now = _hermes_now()
    try:
        response = _client().watch_account(str(account.connection_id), on=True)
    except ToolGatewayError as exc:
        logger.info("awareness: the Portal does not push %s (%s); it is pulled", account.key, exc.code)
        # The Portal's own Retry-After (409 watch_busy, 504 PROVIDER_TIMEOUT: up to 15 minutes) sets
        # when the first watcher tick after it asks again; never a wake, and the pull goes on.
        named = _named_wait(exc)
        if exc.code in _NOT_WATCHED_RETRY:
            wait = _NOT_WATCHED_RETRY[exc.code]
            if exc.code == "watch_busy" and named is not None:
                wait = named
            write_state(_tried_key(account.key), (now + wait).isoformat() if wait is not None else _NEVER)
            return None, False
        if isinstance(exc, (GatewayAuthError, GatewayUnavailable)):
            write_state(_tried_key(account.key), (now + _OFF_RETRY).isoformat())
            return None, False
        # It may have reached the gateway (a timeout, a 5xx): withdrawing must ask it later.
        write_state(_tried_key(account.key), (now + (named if named is not None else _OFF_RETRY)).isoformat())
        return None, True
    delete_state(_tried_key(account.key))
    if not response["watched"]:
        write_state(_tried_key(account.key), (now + _OFF_RETRY).isoformat())
        return None, False
    mode = ",".join(sorted({str(t["type"]) for t in response["triggers"]})) or None
    return mode, True


def mirrored_since(account: WatchAccount) -> Optional[str]:
    """When the Portal confirmed it watches the account (ISO), or None: not registered, or not confirmed."""
    held = read_state(_mirrored_key(account.key))
    return None if held is None or held[0] == _MAYBE else held[1]


_WITHDRAW = "portal_unwatch:"
_MAYBE = "unconfirmed"  # a watch request that may have reached the gateway


# What a DELETE answered (``withdraw_watch``): the Portal holds nothing more; consent stopped there and
# it finishes removing the vendor's triggers itself (502 ``watch_cleanup_pending``, retried hourly by the
# Portal); or not confirmed, so Hermes asks again on every later awareness run.
WITHDRAWN, CLEANUP_PENDING, UNCONFIRMED = "withdrawn", "cleanup_pending", "unconfirmed"
_CLEANUP_PENDING_CODE = "watch_cleanup_pending"


def owe_withdrawal(account: WatchAccount) -> bool:
    """Record that the Portal must stop watching the account (call under ``watch_change_lock``, after
    the user's "no" is saved). False when there is nothing to ask: not a pushed app, no connection id,
    or the Portal never took (nor could have taken) this watch."""
    if account.app not in _PUSHED or not account.connection_id:
        return False
    if read_state(_mirrored_key(account.key)) is None:
        return False
    delete_state(_mirrored_key(account.key))
    write_state(_WITHDRAW + account.connection_id, account.key)
    return True


def withdraw_owed(account: WatchAccount) -> str:
    """Ask the Portal now for the unwatch :func:`owe_withdrawal` recorded: ``WITHDRAWN`` (200, or 404:
    push off, nothing held), ``CLEANUP_PENDING`` (consent stopped, the Portal clears the vendor side
    itself) or ``UNCONFIRMED``, which stays owed and is retried by :func:`retry_withdrawals`."""
    return _withdraw(str(account.connection_id))


def withdraw_watch(account: WatchAccount) -> str:
    """:func:`owe_withdrawal` then :func:`withdraw_owed`, under the lock."""
    from awareness.consent import watch_change_lock

    with watch_change_lock():
        owed = owe_withdrawal(account)
    return withdraw_owed(account) if owed else WITHDRAWN


def cancel_withdrawal(account: WatchAccount) -> None:
    """The user watches the connection again before the Portal confirmed the stop: the newer choice
    wins (call under ``watch_change_lock``); the watch is offered to the Portal afresh."""
    if account.connection_id:
        delete_state(_WITHDRAW + account.connection_id)


def _withdraw(connection_id: str) -> str:
    """Send the owed unwatch, as the connection's Portal owner, only if it is still owed right before it
    goes: a newer watch cancelled it (its PUT then goes after this, never before)."""
    from awareness.consent import watch_change_lock, watched_accounts
    from tools.connectors.gateway.errors import GatewayUnavailable, ToolGatewayError

    with _portal_owner(connection_id):
        with watch_change_lock():
            if read_state(_WITHDRAW + connection_id) is None or any(
                    a.connection_id == connection_id for a in watched_accounts()):
                return WITHDRAWN  # the user's newer choice is to watch it: nothing to withdraw
        outcome = WITHDRAWN
        try:
            _client().watch_account(connection_id, on=False)
        except ToolGatewayError as exc:
            if exc.code == _CLEANUP_PENDING_CODE:
                outcome = CLEANUP_PENDING
            elif not (isinstance(exc, GatewayUnavailable) and exc.status == 404):
                logger.info("awareness: the Portal did not stop watching %s yet (%s); retrying later", connection_id, exc)
                return UNCONFIRMED
        delete_state(_WITHDRAW + connection_id)
        return outcome


def pending_withdrawals() -> list[str]:
    return [key[len(_WITHDRAW):] for key in state_keys(_WITHDRAW)]


def retry_withdrawals() -> int:
    """Retry every unwatch the Portal has not confirmed; returns how many are still pending. Read under
    ``watch_change_lock``: a pending unwatch whose connection is watched again was cancelled by that
    watch (:func:`cancel_withdrawal`), so one still pending here is always owed, never dropped."""
    from awareness.consent import watch_change_lock, watched_accounts

    for key in state_keys(_IN_FLIGHT):
        connection_id = key[len(_IN_FLIGHT):]
        with watch_change_lock():
            held = read_state(key)
            if held is None or any(a.connection_id == connection_id for a in watched_accounts()):
                continue  # reconciled meanwhile, or still consented: its own answer (or ensure_mirrored) settles it
            # Stopped while its watch request was out, and never reconciled (the process died): the
            # request may have reached the Portal, so the unwatch is owed.
            write_state(_WITHDRAW + connection_id, held[0])
            delete_state(key)
    # Each sent by the connection's Portal owner, which re-reads whether it is still owed (a new watch
    # cancels it) right before it goes; never under watch_change_lock (the owner is taken first).
    return sum(_withdraw(connection_id) == UNCONFIRMED for connection_id in pending_withdrawals())


def _tried_key(key: str) -> str:
    return f"portal_watch_tried:{key}"


_NEVER = "never"  # offered again only on the user's own new watch


def ensure_mirrored(account: WatchAccount) -> Optional[str]:
    """Offer the Portal a watch it does not hold yet, once its last answer's wait has passed (event
    push switched on after the user chose to watch, the Portal no longer busy). Only the consented
    account's own id is ever sent; an answer that needs the user's new choice (a retired connection, a
    foreign trigger) is never retried here. None when nothing was sent."""
    from datetime import datetime

    held = read_state(_mirrored_key(account.key))
    if account.app not in _PUSHED or not account.connection_id or (held is not None and held[0] != _MAYBE):
        return None
    tried = read_state(_tried_key(account.key))
    if tried is not None and (tried[0] == _NEVER or _hermes_now() < datetime.fromisoformat(tried[0])):
        return None
    return mirror_watch(account, True)


def forget_mirror(key: str) -> None:
    for state in (_mirrored_key(key), _tried_key(key)):
        delete_state(state)


def _committable(running: frozenset[str]) -> dict[str, WatchAccount]:
    """The watched accounts an event may be queued under, read when it is committed (an events read
    waits up to ``_WAIT_SECONDS``, and any watcher's tick reads every account's events): consented,
    its watcher running then and when the read began, and its app still on for this agent. An account
    the user paused or turned off meanwhile takes nothing, as its own pull would not."""
    from tools.connectors.gateway import config as gateway_config

    from awareness.watch_jobs import running_watches  # health: allow PLC0415 -- awareness.watch_jobs imports this module

    now_running = running_watches()
    return {a.key: a for a in watched_accounts() if a.key in running and a.key in now_running
            and a.app is not None and gateway_config.connector_allowed(a.app)}


def _commit(events: list[dict[str, Any]], running: frozenset[str], reads: Optional[_Reads] = None) -> int:
    """Queue the events' items under their watched accounts whose watcher is running (a paused or
    removed watcher's account takes nothing, as its own pull would not); returns how many rows were new.
    Recheck eligibility after the bounded detail reads, under the watch-change lock with each row's
    commit: an account paused, stopped (or stopped and watched again since ``reads`` began) or an app
    turned off meanwhile takes nothing. Share the read budget across all pages of this events read."""
    watched = _committable(running)
    now = _hermes_now()
    reads = reads if reads is not None else _Reads(running)
    by_account: dict[str, dict[str, Change]] = {}
    revisions: dict[str, list[tuple[dict, str, str, str]]] = {}
    for event in events:
        app, data = str(event["connector"]), event.get("data")
        key = f"{app}@{event['connectionId']}"
        if key not in watched or app not in _PUSHED or not isinstance(data, Mapping):
            continue  # not (or no longer) watched, or nothing to shape: the pull reads it
        if app == "gmail":
            item = reads.gmail(watched[key], data)
        elif app == "googlecalendar":
            item = reads.calendar(watched[key], data)
        else:
            item = _slack(data)
        definition = DEFINITIONS[app]
        item_id = item_key(definition, item) if item else None
        if item is None or item_id is None:
            continue
        summary = summarize(definition, item)
        ctx = TickContext(now=now, window_days=definition.window_days, cursor=read_cursor(key))
        kind = FILTERS[app](item, ctx)
        # Queued only if it moved out of the window, or (a cancellation without its start) where it was
        # is upcoming inside it: judged where the rows commit (commit_tick).
        late = calendar_at_commit(item, ctx) if app == "googlecalendar" and not kind else None
        kind, out, within = (kind, "", "") if late is None else late
        if app == "googlecalendar":
            # Noted even when filtered; stale revisions and moves are judged where the rows commit.
            revisions.setdefault(key, []).append((item, item_id if kind else "", out, within))
        if "dmarc_pass" in definition.summary and "dmarc_pass" not in summary:
            # The sender check was not made (no headers read): never queued unchecked; the pull reads it.
            continue
        if kind:
            by_account.setdefault(key, {})[item_id] = Change(app=app, item_id=item_id, kind=kind, summary=summary)
    check_run()
    queued = 0
    for key in {**by_account, **revisions}:
        if key not in reads.generations:
            continue
        with current_watch(key, reads.generations[key]) as current:
            if current and key in _committable(running):
                queued += commit_tick(key, list(by_account.get(key, {}).values()), None, source=ChangeSource.push,
                                      event_revisions=_event_revisions(revisions.get(key, [])))
    return queued


def _event_revisions(seen: list[tuple[dict, str, str, str]]) -> list[EventRevision]:
    return [r for r in (event_revision(item, item_id or None, out, within) for item, item_id, out, within in seen)
            if r is not None]


def ingest_events(running: frozenset[str], *, wait: int = _WAIT_SECONDS) -> int:
    """Read the Portal's events since the profile's cursor and queue those of the ``running``
    watchers' accounts; returns rows queued. A no-op without an id-keyed hosted watch, within a
    minute of the last read, or when the gateway has no event push. Stops (``check_run``) before each
    read and before anything is committed, like the pull."""
    from tools.connectors.gateway.errors import GatewayUnavailable, ToolGatewayError

    if not any(a.app and a.connection_id for a in watched_accounts()):
        return 0
    # The due check and its claim are one transaction: of concurrent watcher ticks exactly one reads.
    if not claim_interval(_LAST_READ, _hermes_now().isoformat(), _READ_EVERY.total_seconds()):
        return 0
    stored = read_cursor(EVENTS_CURSOR)
    cursor = stored or "0"
    queued = 0
    client = _client()
    reads = _Reads(running)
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
        queued += _commit(list(response["events"]), running, reads)
        if response["cursor"] == cursor:
            break
        # After the rows (a crash re-reads, never skips), and only from where this read started: a
        # slower reader can never move the cursor back over one a newer read stored.
        if not advance_cursor(EVENTS_CURSOR, stored, str(response["cursor"])):
            break
        stored = cursor = str(response["cursor"])
        if not response["events"]:
            break
    return queued
