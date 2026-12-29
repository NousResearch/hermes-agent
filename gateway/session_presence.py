"""Which attached clients were used recently: per connection and session, in memory.

A notification plugin asks, at the end of a turn, whether someone is at a client that shows the
session, so a phone can stay quiet. Each connection keeps, per session, the newest "last input"
time of two sources: input the owner itself sees on that connection (``INPUT_METHODS`` via
``touch`` from ``AuthorityConnection.dispatch``, and a result frame answering a server request a
reconnecting viewer is handed again, a skip or cancel included, via ``seen``) and the client's own
``client.activity`` reports (``report``), which say how long ago the user last touched the device or
the Hermes window. Idle time is simply ``now - last input``: no timer ages a record out, so it grows
until new input. Non-`away` reports replace only previously reported ``(_REPORTED, session_id)``
entries and never erase owner-seen input. ``away`` (screen locked, machine suspending) clears the
connection's records up to its receipt time, and each source keeps at most ``MAX_SESSIONS`` records,
dropping the least recently touched.

In addition to per-session records (``viewers``), each connection tracks connection-level activity
(``read_client`` / ``active_clients``) so a notification plugin can tell whether the user is active
at a computer across any open view or profile on the same gateway. Non-`away` reports replace only
previously reported ``(_REPORTED, session_id)`` entries and never erase owner-seen input. An empty
non-`away` report with explicit ``can_alert`` (``True`` or ``False``) updates the connection-level
report without erasing ``_client_seen``; an empty report omitting ``can_alert`` (legacy withdrawal)
clears the connection-level report and only clears ``_client_seen`` when no newer owner-seen input
arrived after the report's receipt time. Explicit ``away: True`` clears reported records plus
owner-seen records whose ``last_input`` is at or before ``reported_at``. Detaching from a session
drops only that session's report and leaves connection-level presence intact.

One socket can serve several profiles, and session ids are unique only per profile. Owner-seen
input is kept for the profile whose authority saw it. A report names sessions by id alone, so it is
kept unresolved and resolved at read time: it counts for the one profile this connection is attached
to that id in, and for none while the id names attached sessions in more than one (no evidence is
made up). Resolving at read time also counts a report that raced ahead of its attach. Once the
connection is attached to no session of an id, its report for that id is dropped (``detached``), so
it never counts for another profile's same-id session attached later.

A record is read only while its connection is attached to that session (``viewers``), so a detached
or closed client is never a viewer. Nothing is persisted: a restarted owner knows nobody. No
permission, prompt or toolset reads any of it.

An applied non-``away`` report also pushes the timeout clock of the open clarify requests of the
sessions it names to ``now + clarify_timeout`` (:func:`_touch_clarify`), so the wait is measured
from the user's last interaction, not from when the question went out. A report naming no session
at all (``sessions: []``, a connection-level claim: the Desktop's view is unroutable on a shared
socket) extends the requests of the sessions attached to that same transport, never another
connection's or profile's. ``away`` reports clear presence and never extend a deadline.
"""
from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_log = logging.getLogger(__name__)
# Server monotonic receipt time (and per-connection sequence) stamped by the WS reader before queueing.
_RECEIVED_AT: ContextVar[float | None] = ContextVar('session_presence_received_at', default=None)
_RECEIVED_SEQ: ContextVar[int] = ContextVar('session_presence_received_seq', default=0)


def current_receipt_order() -> tuple[float, int] | None:
    """The ``(received_at, seq)`` order bound by :func:`receipt_time`, or None when unbound."""
    at = _RECEIVED_AT.get()
    return None if at is None else (at, _RECEIVED_SEQ.get())


@contextmanager
def receipt_time(at: float | None, seq: int = 0):
    """Bind the server monotonic receipt timestamp and optional per-connection sequence for dispatch."""
    if at is None:
        yield
        return
    at_token = _RECEIVED_AT.set(at)
    seq_token = _RECEIVED_SEQ.set(seq)
    try:
        yield
    finally:
        _RECEIVED_SEQ.reset(seq_token)
        _RECEIVED_AT.reset(at_token)

MAX_SESSIONS = 16
# The longest session id presence keeps: a report or an input naming a longer one is no evidence.
MAX_SESSION_ID_CHARS = 256
# Requests that are the user's own hand on this connection for ``params['session_id']``.
# ``session.resume`` / attach is not: opening a window is not being at it. ``clarify.lock`` would
# be, but it names a request id, not a session, so ``touch`` cannot place it.
INPUT_METHODS = frozenset({'prompt.submit', 'prompt.steer_queued', 'prompt.replace_queued', 'prompt.resume_queue',
                           'prompt.send_queued_next',
                           'approval.respond', 'clarify.respond', 'session.interrupt', 'session.steer',
                           'session.redirect'})
_BASES = ('system', 'page')


# The key of a reported record: a report names no profile (see the module docstring).
_REPORTED = object()


@dataclass
class _Record:
    last_input: float  # time.monotonic()
    basis: str  # 'input' (seen by the owner) or the reported 'system' / 'page'
    can_alert: bool | None = None  # None for owner-seen input; a report always carries one
    reported_at: float | None = None  # server monotonic receipt time for reported records


def _is_stale(existing: _Record | None, reported_at: float | None) -> bool:
    return (existing is not None and reported_at is not None
            and existing.reported_at is not None and reported_at < existing.reported_at)


class ClientPresence:
    """One connection's records, newest-touched last, keyed ``(profile_id, session_id)`` for
    owner-seen input and ``(_REPORTED, session_id)`` for the last report, at most ``MAX_SESSIONS`` of
    each. Written from the socket's reader (touched input, reports) and read from turn threads, so
    every access holds the lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self.connection_id: str = uuid.uuid4().hex
        self._records: OrderedDict[tuple, _Record] = OrderedDict()
        self._client_seen: _Record | None = None
        self._client_report: _Record | None = None
        self._last_reported_at: float | None = None
        self._last_away_at: float | None = None

    def seen(self, profile_id, session_id, at):
        """Owner-seen input for *session_id* of the profile *profile_id* at *at*."""
        key = (profile_id, session_id)
        with self._lock:
            if self._last_away_at is not None and at <= self._last_away_at:
                _log.debug('client.activity stale seen ignored at=%.3f last_away=%.3f', at, self._last_away_at)
                return
            record = self._records.get(key)
            # An older time than the record's never moves its clock back.
            if record is None or at >= record.last_input:
                self._keep(key, _Record(at, 'input'))
            if self._client_seen is None or at >= self._client_seen.last_input:
                self._client_seen = _Record(at, 'input')

    def reported(self, session_ids, at, basis, can_alert, *, connection_active=None,
                 reported_at: float | None = None, away: bool = False) -> bool:
        """Apply a report: input at *at* for each of *session_ids*, replacing only previously
        reported ``(_REPORTED, *)`` entries (never erasing owner-seen records). Explicit
        ``away=True`` delegates to :meth:`clear` bounded by *reported_at*. Out-of-order reports
        older than the latest receipt are ignored. Returns whether input was applied (False for a
        stale report or an ``away`` clear)."""
        if away:
            self.clear(reported_at=reported_at)
            return False
        listed = set(session_ids)
        with self._lock:
            if (reported_at is not None and self._last_reported_at is not None
                    and reported_at < self._last_reported_at):
                _log.debug('client.activity stale report ignored reported_at=%.3f last=%.3f',
                           reported_at, self._last_reported_at)
                return False
            if reported_at is not None:
                self._last_reported_at = reported_at
            for key in [k for k in self._records if k[0] is _REPORTED and k[1] not in listed]:
                if not _is_stale(self._records[key], reported_at):
                    del self._records[key]
            for session_id in session_ids:
                key = (_REPORTED, session_id)
                if not _is_stale(self._records.get(key), reported_at):
                    self._keep(key, _Record(at, basis, can_alert, reported_at=reported_at))
            action = self._apply_client_report(session_ids, at, basis, can_alert, connection_active, reported_at)
            _log.debug('client.activity %s sessions=%d basis=%s can_alert=%s reported_at=%s',
                       action, len(session_ids), basis, can_alert, reported_at)
            return True

    def _apply_client_report(self, session_ids, at, basis, can_alert, connection_active, reported_at) -> str:
        if session_ids:
            if not _is_stale(self._client_report, reported_at):
                self._client_report = _Record(at, basis, can_alert, reported_at=reported_at)
            return 'sessions'
        if connection_active is True:
            if not _is_stale(self._client_report, reported_at):
                self._client_report = _Record(at, basis, True, reported_at=reported_at)
            return 'connection_active'
        if connection_active is False or (connection_active is None and can_alert is False):
            # Explicit can_alert=False with empty sessions records a negative connection-level report
            # (matching non-empty can_alert=False) and preserves _client_seen.
            if not _is_stale(self._client_report, reported_at):
                self._client_report = _Record(at, basis, False, reported_at=reported_at)
            return 'connection_inactive'
        if not _is_stale(self._client_report, reported_at):
            self._client_report = None
        if reported_at is None or (self._client_seen is not None and self._client_seen.last_input <= reported_at):
            self._client_seen = None
        return 'legacy_withdraw'

    def _keep(self, key, record):
        self._records[key] = record
        self._records.move_to_end(key)
        # The bound is per source: a report may name MAX_SESSIONS sessions, and input seen on them
        # must not push those reports (their ``can_alert``) out, nor a report the newer input.
        reported = key[0] is _REPORTED
        same = [other for other in self._records if (other[0] is _REPORTED) is reported]
        for oldest in same[:-MAX_SESSIONS]:
            del self._records[oldest]

    def clear(self, *, reported_at: float | None = None):
        with self._lock:
            if reported_at is None:
                self._records.clear()
                self._client_report = None
                self._client_seen = None
                self._last_reported_at = None
                self._last_away_at = None
                _log.debug('client.activity cleared (unbounded)')
                return
            if self._last_reported_at is not None and reported_at < self._last_reported_at:
                _log.debug('client.activity stale away ignored reported_at=%.3f last=%.3f',
                           reported_at, self._last_reported_at)
                return
            self._last_reported_at = reported_at
            if self._last_away_at is None or reported_at > self._last_away_at:
                self._last_away_at = reported_at
            for key in [k for k in self._records if k[0] is _REPORTED or self._records[k].last_input <= reported_at]:
                if not _is_stale(self._records[key], reported_at):
                    del self._records[key]
            if not _is_stale(self._client_report, reported_at):
                self._client_report = None
            if self._client_seen is not None and self._client_seen.last_input <= reported_at:
                self._client_seen = None
            _log.debug('client.activity cleared away reported_at=%.3f kept_seen=%s',
                       reported_at, self._client_seen is not None)

    def forget_report(self, session_id):
        with self._lock:
            self._records.pop((_REPORTED, session_id), None)

    def read(self, profile_id, session_id, now, *, reported=True):
        """``(idle_seconds, basis, can_alert)`` for *session_id* of *profile_id*, or None when nothing
        was seen: the newer of its owner-seen input and, when *reported*, the last report naming it."""
        with self._lock:
            seen = self._records.get((profile_id, session_id))
            report = self._records.get((_REPORTED, session_id)) if reported else None
            return _read_pair(seen, report, now)

    def read_client(self, now):
        """``(idle_seconds, basis, can_alert)`` for this connection as a whole, or None when nothing
        was seen: the newer of its connection-level owner-seen input and its last connection-level
        report."""
        with self._lock:
            return _read_pair(self._client_seen, self._client_report, now)


def _read_pair(seen: _Record | None, report: _Record | None, now: float):
    if report is None:
        if seen is None:
            return None
        newest = seen
        can_alert = None
    elif seen is not None and seen.last_input > report.last_input:
        newest = seen
        # A fresh owner-seen input supersedes a stale negative report received before it.
        # A can_alert=False report received at or after the input still wins; positive
        # can_alert=True survives across the client's throttle window until withdrawn/replaced/away.
        receipt = report.reported_at if report.reported_at is not None else report.last_input
        can_alert = None if (report.can_alert is False and seen.last_input > receipt) else report.can_alert
    else:
        newest = report
        can_alert = report.can_alert
    return (max(0.0, now - newest.last_input), newest.basis, can_alert)


def touch(connection, method, params):
    """Record the owner-seen input *method* is for its session on *connection*'s transport. A prompt the
    client sent by itself (``automatic``: a CLI ``/goal`` or ``/loop`` turn) is nobody's input."""
    session_id = params.get('session_id')
    if method in INPUT_METHODS and not params.get('automatic') and _session_id(session_id):
        seen(connection, session_id)


def seen(connection, session_id):
    """Owner-seen input for *session_id* on *connection*, kept for the profile of the authority it
    was dispatched on. Reads attributes with defaults only, whatever connection it is handed; both
    callers log a failure and carry on, so observing input never fails (or changes the answer of)
    the request it runs in."""
    presence = getattr(getattr(connection, 'transport', None), 'client_presence', None)
    if presence is not None:
        profile_id = getattr(getattr(connection, 'authority', None), 'profile_id', None)
        at = _RECEIVED_AT.get()
        presence.seen(profile_id, session_id, time.monotonic() if at is None else at)


def _session_id(value):
    return isinstance(value, str) and 0 < len(value) <= MAX_SESSION_ID_CHARS


def _idle_problem(idle):
    if isinstance(idle, bool) or not isinstance(idle, (int, float)):
        return True
    try:
        return not math.isfinite(idle) or idle < 0
    except OverflowError:  # an int no float can hold
        return True


def activity_problem(params) -> str | None:
    """Why *params* is not a ``client.activity`` report (None when it is one)."""
    sessions = params.get('sessions')
    if (not isinstance(sessions, list) or len(sessions) > MAX_SESSIONS
            or not all(_session_id(sid) for sid in sessions)):
        return (f'sessions must be a list of at most {MAX_SESSIONS} session ids '
                f'of at most {MAX_SESSION_ID_CHARS} characters')
    if _idle_problem(params.get('idle_seconds')):
        return 'idle_seconds must be a number >= 0'
    if params.get('basis') not in _BASES:
        return 'basis must be "system" or "page"'
    if 'can_alert' in params and params['can_alert'] is not None and not isinstance(params['can_alert'], bool):
        return 'can_alert must be a boolean or null'
    if 'away' in params and not isinstance(params['away'], bool):
        return 'away must be a boolean'
    return None


def report(transport, params, *, now: float | None = None) -> str | None:
    """Apply one ``client.activity`` call to *transport*'s presence; why it was refused, else None.
    *now* (or the receipt time bound by :func:`receipt_time`) is the server monotonic receipt time.
    A transport that keeps no presence (stdio) accepts and ignores it."""
    presence = getattr(transport, 'client_presence', None)
    if presence is None:
        return None
    if problem := activity_problem(params):
        _log.debug('client.activity refused: %s', problem)
        return problem
    if now is None:
        now = _RECEIVED_AT.get()
    receipt = time.monotonic() if now is None else now
    if params.get('away', False):
        presence.clear(reported_at=receipt)
        return None
    raw_can_alert = params.get('can_alert')
    has_can_alert = raw_can_alert is not None
    can_alert = raw_can_alert if has_can_alert else True
    # Tri-state for empty reports: True / False (explicit) vs None (omitted/null legacy withdrawal).
    connection_active = raw_can_alert if has_can_alert else None
    applied = presence.reported(
        params['sessions'],
        receipt - params['idle_seconds'],
        params['basis'],
        can_alert,
        connection_active=connection_active,
        reported_at=receipt,
    )
    if applied:
        _touch_clarify(params['sessions'], transport)
    return None


def _attached_sessions(transport) -> list[str]:
    """The live sessions *transport* is attached to in this process, across every profile it serves.

    A connection-level report names no session, so it can only speak for the sessions this very
    transport already shows: the attachments :func:`viewers` reads, never another connection's or
    profile's session.
    """
    authority = getattr(getattr(transport, 'authority_connection', None), 'authority', None)
    if authority is None:
        return []
    from gateway.session_authorities import all_authorities
    attached = []
    for auth in all_authorities(getattr(authority, 'runner', None)) or [authority]:
        if getattr(auth, 'events', None) is None:
            continue
        for session_id in list(getattr(auth, 'sessions', None) or {}):
            if _attached(auth, transport, session_id):
                attached.append(session_id)
    return attached


def _touch_clarify(session_ids, transport=None) -> None:
    """Push the deadline of the open clarify requests to ``now + clarify_timeout``: of *session_ids*,
    or, for a connection-level report naming none, of the sessions attached to *transport*.

    A hook, not an RPC: both request registries (the owner's ``gateway/session_server_requests`` and
    the standalone sidecar's ``tui_gateway/server_requests``) read their deadline again on every
    slice, so an open card survives as long as the user is typing in it. Imported lazily: the
    registries import this module, and a report must never fail because nothing could be extended.
    """
    try:
        ids = list(session_ids)
        if not ids and transport is not None:
            ids = _attached_sessions(transport)
        if not ids:
            return
        from gateway.session_server_requests import touch_open as touch_gateway
        from tui_gateway.server_requests import touch_open as touch_sidecar
        touch_gateway(ids)
        touch_sidecar(ids)
    except Exception:  # health: allow BLE001 -- observing activity never fails the report it arrived in
        _log.debug('clarify deadline touch failed', exc_info=True)


def _attached(authority, transport, session_id):
    live = authority.sessions.get(session_id)
    return live is not None and any(authority.events.get(actor.transport_id) is transport
                                    for actor in list(live.subscribers.values()))


def _attached_elsewhere(authority, transport, session_id):
    """Whether *transport* is also attached to a same-id session of another profile in this process."""
    from gateway.session_authorities import all_authorities
    return any(_attached(other, transport, session_id)
               for other in all_authorities(getattr(authority, 'runner', None)) if other is not authority)


def detached(authority, transport, session_id):
    """*transport* left *session_id* on *authority*. Once it is attached to no session of that id in
    this process its report for the id is dropped, so the report never counts for another profile's
    same-id session it attaches later; a report sent before the first attach still counts."""
    presence = getattr(transport, 'client_presence', None)
    if presence is not None and not (_attached(authority, transport, session_id)
                                     or _attached_elsewhere(authority, transport, session_id)):
        presence.forget_report(session_id)


def _is_closed(transport) -> bool:
    return getattr(transport, '_closed', False) is True


def _is_retired(authority) -> bool:
    return getattr(authority, 'retired', False) is True


def _connection_id(transport, transport_id: str | None = None) -> str:
    """Opaque per-connection token for presence entries (never a raw CPython ``id()`` address)."""
    cid = getattr(transport, 'connection_id', None)
    if isinstance(cid, str) and cid:
        return cid
    presence = getattr(transport, 'client_presence', None)
    pcid = getattr(presence, 'connection_id', None)
    if isinstance(pcid, str) and pcid:
        return pcid
    if isinstance(transport_id, str) and transport_id:
        return transport_id
    fallback = uuid.uuid4().hex
    try:
        transport.connection_id = fallback
    except (AttributeError, TypeError):
        pass
    return fallback


def _client_entry(transport, seen_here, *, transport_id: str | None = None) -> dict:
    identity = getattr(transport, 'client_identity', None) or {}
    idle, basis, can_alert = seen_here or (None,) * 3
    return {'name': identity.get('name'), 'kind': identity.get('kind'), 'idle_seconds': idle,
            'basis': basis, 'can_alert': can_alert, 'connection_id': _connection_id(transport, transport_id)}


def viewers(authority, session_id) -> list[dict]:
    """One entry per live connection attached to the live *session_id* on *authority* right now:
    ``{name, kind, idle_seconds, basis, can_alert, connection_id}`` (``name``/``kind`` None without
    a hello, ``idle_seconds``/``basis`` None when nothing was seen for this session, ``can_alert``
    None while no report of this connection counts for it; a report that leaves ``can_alert`` out
    says True). ``[]`` for a retired authority or a session that is not live here."""
    if _is_retired(authority):
        return []
    live = authority.sessions.get(session_id)
    if live is None:
        return []
    now = time.monotonic()
    entries = []
    for actor in list(live.subscribers.values()):
        transport = authority.events.get(actor.transport_id)
        if transport is None or _is_closed(transport):
            continue
        presence = getattr(transport, 'client_presence', None)
        seen_here = None if presence is None else presence.read(
            authority.profile_id, session_id, now, reported=not _attached_elsewhere(authority, transport, session_id))
        entries.append(_client_entry(transport, seen_here, transport_id=actor.transport_id))
    return entries


def active_clients(authority) -> list[dict]:
    """One entry per live client connection across this gateway process right now:
    ``{name, kind, idle_seconds, basis, can_alert, connection_id}`` (``name``/``kind`` None without
    a hello, ``idle_seconds``/``basis`` None when nothing was seen on this connection, ``can_alert``
    None while no connection-level report is active). Enumerates live transports across all
    non-retired authorities of the same runner (or *authority* alone), deduplicated by transport
    identity and skipping closed transports."""
    from gateway.session_authorities import all_authorities
    authorities = all_authorities(getattr(authority, 'runner', None)) or (authority,)
    now = time.monotonic()
    seen_transports: set[int] = set()
    entries: list[dict] = []
    for auth in authorities:
        if _is_retired(auth):
            continue
        for transport_id, transport in list((getattr(auth, 'events', None) or {}).items()):
            if transport is None or _is_closed(transport):
                continue
            tid = id(transport)
            if tid in seen_transports:
                continue
            seen_transports.add(tid)
            presence = getattr(transport, 'client_presence', None)
            seen_here = None if presence is None else presence.read_client(now)
            entries.append(_client_entry(transport, seen_here, transport_id=transport_id))
    return entries
