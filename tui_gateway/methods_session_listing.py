"""Session listing helpers split out of ``methods_session`` (exact-title lookup + resurrection).

``methods_session`` is over its file-size cap and may only go down; these helpers are
self-contained listing behaviour published onto the server by ``bind_module`` exactly like the
handlers that call them.
"""

from __future__ import annotations

import contextlib

from .method_ctx import bind_module

# Bodies below run rebound onto server.py globals (bind_module): bare `_ok`/`_err`/`_row_of` resolves there.


def _unarchive_recoverable(persistence, session_id: str) -> bool:
    """``unarchive_recoverable`` that works on a read-only listing handle (foreign profile):
    the rare write escalates to a short-lived writer handle instead of writing on the reader."""
    if not persistence.read_only:
        return persistence.sessions.unarchive_recoverable(session_id)
    from persistence_assembly import open_persistence
    try:
        writer = open_persistence(persistence.scope, eager=True)
    except Exception:
        logger.warning("Bot Chat unarchive skipped: writer unavailable for %s", persistence.scope.profile_dir,
                       exc_info=True)
        return False
    try:
        return writer.sessions.unarchive_recoverable(session_id)
    finally:
        with contextlib.suppress(Exception):
            writer.close()


def _session_list_by_title(rid, persistence, title_lookup: str) -> dict:
    """EXACT-title lookup (title as identity), window-free on purpose (a busy profile's windowed listing can
    push the row out). Hidden rows resolve (canonical chats are born hidden); archived / deny-listed do not;
    lineages resolve to the live tip (``resolved_id``)."""
    row = _row_of(persistence.sessions.get_by_title(title_lookup))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    if row and row.get("archived"):
        from bots.roster_probe import BOT_CHAT_TITLE
        # A Bot Chat archived by the ws-orphan reaper / agent_close is an accident (the desktop would mint
        # replacements forever): resurrect recoverable reasons only. Re-fetch by ID — title is not UNIQUE.
        if title_lookup == BOT_CHAT_TITLE and _unarchive_recoverable(persistence, row["id"]):
            # The canonical Bot Chat is identity-scoped: an archive stamped by the ws-orphan reaper or older
            # agent cleanup (ws_orphan_reap / agent_close) is an accident, not user intent, and hiding the
            # row here makes the desktop mint transient replacements forever (#92687). Resurrect it — same
            # recoverable-reason set as stale-route recovery. Deliberate archives (no/explicit end_reason)
            # still hide. Re-fetch by ID: title has no DB-level UNIQUE, so a title re-query could grab a
            # different (still-archived) duplicate row.
            row = _row_of(persistence.sessions.get(row["id"]))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    if not row or row.get("archived") or _denied_source(row):  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        return _ok(rid, {"sessions": []})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    tip = row["id"]
    with contextlib.suppress(Exception):
        # Real compression continuation only: the resolver's unmarked-child fallback could redirect Bot Chat.
        tip = persistence.lineage.tip(row["id"]) or row["id"]
    tip_row = (_row_of(persistence.sessions.get(tip)) or row) if tip != row["id"] else row  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    return _ok(rid, {"sessions": [_session_row_summary(row, tip_row=tip_row, resolved_id=tip,  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
                                                       persistence=persistence)]})


def register(server):
    bind_module(globals(), server)
