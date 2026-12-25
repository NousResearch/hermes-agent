"""The held-row watermark cap and its lease-less staleness gate (#124102).

Split out of :mod:`agent.conversation_compression` (FILE_LINES ratchet): the watermark math the
in-place compaction commit, the proactive prune and micro-compaction share. The origin module
imports :func:`held_watermark` (the agent-bound wrapper) from here.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from session_rules.turns import _loaded_view_content

logger = logging.getLogger("agent.conversation_compression")


def held_archive_watermark(
    session_db: Any, session_id: str, watermark: Optional[int], messages: list, verbatim_tail: Optional[list] = None,
    *, stale_raises: bool = False, persistence: Any = None,
) -> Optional[int]:
    """The in-place archive watermark, capped at the newest durable row the compressor was handed.

    The lease watermark is the newest row in state.db, but a surface compacts the history it holds, and that
    can be older: a Desktop/TUI or CLI ``/compress`` does not hold turns another surface appended to the same
    session since it loaded. Archived under the watermark, those rows would leave every surface's
    history and search, and the summary never saw them. Above the cap they take the concurrent-append path
    instead (cloned after the compacted set).

    Only while the held history is a live prefix of the session: its LAST row names an exact ``_row_id``, and
    that row is still active (after another surface compacted, the held rows are archived and every live row
    would be cloned beside the new summary). An id is exact while its dict is unchanged since it was loaded: a
    dict loaded from the DB is born carrying both the id and the persist marker, and a pass that rewrote its
    content drops the marker and keeps the id (the user/assistant merges in ``repair_message_sequence``, or a
    context engine that rewrites in place). Such a row absorbed later durable rows whose ids are gone from the
    held set, so its id no longer names what the summary covered: capped there, those rows would be cloned
    live beside a summary that already contains them. A trailing row of unknown provenance may be durable
    under the lease watermark without any stamp (the TUI model-switch marker, written with a bare
    ``append_message``); capped below it, the clone would land beside its own carried copy. A ``here N`` tail
    is marker-swept copies, so ``compress_now`` keeps a copy's id only when its source still carried the
    marker; their ids are trusted as given.

    *stale_raises*: the newest exact held row being inactive means another compaction already committed.
    Under the in-place lease that cannot overlap a live compaction, so the lease watermark is returned; a
    lease-less caller (prune, micro-compaction) passes ``True`` and gets :class:`StaleHeldHistory` instead,
    because for it the fallback would publish a stale generation beside the winner. It also catches the
    generation change an id/activity check cannot see: an in-place prune rewrites a row's body under its
    own id, so ``stale_raises`` additionally compares each exact persisted held row against its stored
    payload (through the store's row-version CAS / loader-lens compare — never raw storage bytes against
    a loaded view). That comparison runs for every exact persisted held row, so an unstamped trailing
    message (which caps the watermark through the early return below) cannot suppress it for the durable
    prefix.

    *persistence* is the storage interface handle both store reads go through when the store has one.
    """
    if watermark is None:
        return None
    from agent.context_compressor import _DB_PERSISTED_MARKER, StaleHeldHistory

    def _exact_id(m: dict, copied: bool) -> Optional[int]:
        rid = m.get("_row_id")
        if not isinstance(rid, int) or isinstance(rid, bool) or rid <= 0:
            return None
        return rid if copied or m.get(_DB_PERSISTED_MARKER) else None

    ids = [_exact_id(m, False) for m in messages if isinstance(m, dict)]
    ids += [_exact_id(m, True) for m in (verbatim_tail or ()) if isinstance(m, dict)]
    held = [rid for rid in ids if rid is not None]
    if stale_raises and held:
        # An IN-PLACE commit (the proactive prune) keeps every row id and activity flag, so the liveness
        # check below cannot see it. The stored payloads are the only trace: a held row whose active row
        # now holds something else belongs to a generation this caller never saw, and publishing the held
        # copy would republish the pre-rewrite text over the winner (#124102). Runs before the
        # trailing-row early return: an unstamped trailing message may cap the watermark, but it must not
        # suppress the version check for the durable prefix this caller does hold exactly.
        exact = [m for m in messages if isinstance(m, dict) and _exact_id(m, False) is not None]
        if persistence is not None:
            from agent.compaction.conversation_compression_archive import held_message
            rewritten = persistence.messages.rewritten_held_row_ids(session_id, [held_message(m) for m in exact])
        else:
            rewritten_of = getattr(session_db, "rewritten_held_row_ids", None)
            rewritten = rewritten_of(session_id, exact) if callable(rewritten_of) else None
        if rewritten:
            raise StaleHeldHistory(
                f"held row {min(rewritten)} of session {session_id} was rewritten in place")
    if not ids or ids[-1] is None:
        return watermark
    newest_held = max(held)
    # A lease-less caller checks liveness even when nothing was appended: a commit-time re-check against a
    # watermark read before the slow step never sees newest_held < watermark, yet the winner may have landed.
    if newest_held >= watermark and not stale_raises:
        return watermark
    if persistence is not None:
        from persistence.core.identity import MessageId
        role = persistence.messages.message_role(session_id, MessageId(newest_held))
    else:
        role = session_db.get_message_role(session_id, newest_held)
    if role is None:
        if stale_raises:
            raise StaleHeldHistory(f"held row {newest_held} of session {session_id} is no longer active")
        return watermark
    return min(newest_held, watermark)


def held_history_predates_commit(
    session_id: str, messages: list, verbatim_tail: Optional[list] = None, *, persistence: Any = None,
) -> bool:
    """True when a compaction committed after this history was loaded (#134239).

    Checked under the in-place lease before the summary call, where :func:`held_archive_watermark`'s
    "cannot overlap" premise fails: a contender that queued behind the lease still holds the history it
    loaded before the winner committed, and summarizing it would publish a summary of the pre-commit
    transcript over the winner's. Stale when some held row was archived AND the session has a live
    compaction summary the held history does not name: a current holder names the live summary (a load
    stamps its id, a commit stamps fresh ids) and holds no archived row. Whether the held tip is live does
    not matter (the turn may have flushed a row after the commit). A deleted row with no newer summary is
    not a commit, and a locally repaired row (a merge) is not either, so neither blocks compaction.
    Held rows are matched by exact row id and by ``message_uid``: the gateway's live-replay loader
    stamps no row ids, but every load restores each row's uid and every flush stamps one. Unknown
    provenance (neither, or a handle without the storage interface) stays fresh. A failed store read
    proves nothing either way, so it answers stale: the caller releases its lease and skips this
    cycle rather than unwinding with the lock held or summarizing what it could not check.
    """
    from agent.context_compressor import _DB_PERSISTED_MARKER
    from persistence.core.errors import PersistenceError

    rows = [m for m in (*messages, *(verbatim_tail or ())) if isinstance(m, dict)]
    named = {m["_row_id"] for m in rows if isinstance(m.get("_row_id"), int) and not isinstance(m["_row_id"], bool)}
    exact = {m["_row_id"] for m in rows if m.get(_DB_PERSISTED_MARKER) and m.get("_row_id") in named}
    uids = {m["message_uid"] for m in rows
            if m.get(_DB_PERSISTED_MARKER) and isinstance(m.get("message_uid"), str) and m["message_uid"]}
    if persistence is None or not (exact or uids):
        return False
    # A summary merged into a tail row keeps that row's uid (with a fresh row id), so a held uid names the
    # live summary only when the held copy also carries the summary's text, stored or as a load returns it.
    held = {m["message_uid"]: m.get("content") for m in rows if m.get("message_uid") in uids}

    try:
        archived = bool(exact) and not exact <= set(persistence.messages.active_message_ids(session_id))
        transcript = persistence.messages.read_transcript(session_id)
        archived = archived or not uids <= {row.message_uid for row in transcript if row.message_uid}
        if not archived:
            return False
        return any(row.compressed_summary and row.id not in named
                   and held.get(row.message_uid) not in (row.content, _loaded_view_content(row.role, row.content))
                   for row in transcript)
    except PersistenceError as exc:
        logger.warning("held-history check for session %s failed (%s); skipping this compression cycle",
                       session_id, type(exc).__name__)
        return True


def held_watermark(agent: Any, watermark: Optional[int], messages: list, verbatim_tail: Optional[list]) -> Optional[int]:
    """The in-place commit's cap; see :func:`held_archive_watermark`."""
    from agent.agent_init_session import agent_interface
    return held_archive_watermark(agent._session_db, agent.session_id, watermark, messages, verbatim_tail,
                                  persistence=agent_interface(agent))
