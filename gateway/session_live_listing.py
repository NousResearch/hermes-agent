"""The live session feeds (``session.list`` live scope, ``session.active_list``) read off the loop.

Both feeds cover every session in ``authority.sessions``, which can hold thousands of rows (mostly
finished cron runs; boot restores only open sessions, an ended one comes back on first touch).
Walking it one row at a time on the loop cost three full hydrations plus a receipt JSON parse per
session: the loop stalled past 10 s, WS writes and the Telegram adapter's ``updater.stop()`` missed
their deadlines (#141236).

Here the loop does only in-memory work (authorization, and the handle built from the batch read); the
store facts for a batch of sessions are ONE worker-thread read: picker columns, runtime revision and
generation, pending admissions, and the local receipt target's ``ended_at``. That hop also masks the
pending admissions under each session's stream lock, which a turn's thread holds while it publishes, and
a history mount's binding (the one store read ``authorize`` makes for a session in memory) is read in a
hop before the batch is authorized.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass

from gateway.session_contract import SessionHandle, SessionRef
from persistence.core.errors import AuthorityRefusal

# Sessions per worker-thread read; each batch is one await, so the loop serves other work between them.
LISTING_BATCH = 256

_SKIPPED_REASONS = frozenset({'permission_denied', 'profile_mismatch', 'not_found'})


@dataclass(frozen=True)
class LiveEntry:
    session_id: str
    live: object
    handle: SessionHandle
    row: dict
    pending: list
    closed: bool


def _store_facts(store, session_ids):
    """Worker thread: ``{sid: row}`` and ``{sid: [pending admission]}`` for *session_ids*, in one read.

    ``target_ended_at`` is the local receipt target's ``ended_at`` (``closed_and_unviewed``'s read). A
    malformed or non-local receipt reads as no target, as ``_local_target`` does."""
    facts = store.sessions.live_listing_facts(session_ids)
    pending = {sid: [{'target_session_id': sid, **asdict(ref)} for ref in refs] for sid, refs in facts.pending.items()}
    return {sid: asdict(row) for sid, row in facts.rows.items()}, pending


def shown_before_read(live) -> frozenset:
    """The admissions a full disk ended unsaved (``LiveSession.shown``), taken BEFORE a pending read:
    their settlement commits, then clears ``shown``, so a row the read saw as started may have no entry
    left by the time ``masked_pending`` runs."""
    if live is None:
        return frozenset()
    with live.event_stream.lock:
        return frozenset(live.shown)


def masked_pending(live, rows, shown_before):
    """``SessionAuthority._pending_rows``: a settlement not yet published still reads as its started claim,
    and a reply a full disk ended unsaved (``LiveSession.shown``, now or before the read) is no longer pending."""
    with live.event_stream.lock:
        settling, shown = dict(live.settling), shown_before | set(live.shown)
    if not settling and not shown:
        return rows
    merged = {row['admission_id']: row for row in rows}
    merged.update(settling)
    return sorted((row for row in merged.values() if row['admission_id'] not in shown), key=lambda row: row['seq'])


def _execution_state(pending) -> str:
    statuses = {row['status'] for row in pending}
    return 'unknown' if 'unknown' in statuses else ('running' if 'started' in statuses else 'idle')


def _readable(authority, actor, session_id) -> bool:
    if session_id not in authority.sessions:
        return False  # retired since the snapshot: a listing never restores a session
    from gateway.session_retirement import LISTING_READ
    token = LISTING_READ.set(True)
    try:
        authority.authorize(actor, SessionRef(actor.profile_id, session_id), 'session:read')
    except AuthorityRefusal as exc:
        if exc.reason not in _SKIPPED_REASONS:
            raise
        return False
    finally:
        LISTING_READ.reset(token)
    return True


def _mount_bindings(store, session_ids):
    """Worker thread: each history mount's stored binding, the one store read ``authorize`` makes for a
    session already in memory (``require_history_access``)."""
    return {sid: store.bindings.history_binding(sid) for sid in session_ids}


def _read_batch(store, lives):
    """Worker thread: the batch's store facts, and each session's pending admissions masked by its
    stream state (both masks take the stream lock)."""
    shown = {sid: shown_before_read(live) for sid, live in lives.items()}
    rows, pending = _store_facts(store, list(lives))
    masked = {sid: masked_pending(live, pending.get(sid, []), shown[sid]) for sid, live in lives.items()}
    return rows, pending, shown, masked


async def live_entries(authority, actor) -> list[LiveEntry]:
    """Every live session *actor* may read, with its handle, picker row and closed-and-unviewed verdict."""
    from gateway.session_history_mount import LISTED_BINDINGS, is_history_mount
    from gateway.session_local_close import closed_idle_unviewed
    from gateway.session_persistence import authority_persistence
    entries = []
    store = authority_persistence(authority)
    snapshot = tuple(authority.sessions)
    for start in range(0, len(snapshot), LISTING_BATCH):
        chunk = snapshot[start:start + LISTING_BATCH]
        mounts = [sid for sid in chunk if (live := authority.sessions.get(sid)) is not None and is_history_mount(live)]
        bindings = {}
        if mounts:
            bindings = await asyncio.to_thread(_mount_bindings, store, mounts)
            if authority.retiring or authority.retired:
                return []
        token = LISTED_BINDINGS.set(bindings)
        try:
            batch = [sid for sid in chunk if _readable(authority, actor, sid)]
        finally:
            LISTED_BINDINGS.reset(token)
        if not batch:
            continue
        lives = {sid: authority.sessions[sid] for sid in batch}
        rows, pending, shown, masked_by_sid = await asyncio.to_thread(_read_batch, store, lives)
        if authority.retiring or authority.retired:
            return []  # parked or unserved during the read: nothing here is this profile's to list any more
        for sid in batch:
            live, row = authority.sessions.get(sid), rows.get(sid)
            if live is None or row is None:
                continue  # retired during the read, or its row was deleted (``_handle``'s not_found)
            # Retired and restored anew during the read: mask by the new entry's stream, as before the hop.
            masked = masked_by_sid[sid] if live is lives[sid] else masked_pending(live, pending.get(sid, []), shown[sid])
            state = _execution_state(masked)
            handle = SessionHandle(SessionRef(authority.profile_id, sid), authority.instance_id, authority.epoch,
                                   row['runtime_revision'], row['runtime_generation'], state)
            entries.append(LiveEntry(sid, live, handle, row, masked,
                                     closed_idle_unviewed(live, state, row['target_ended_at'])))
    return entries
