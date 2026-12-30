"""``SessionMaintenance`` on the sqlite-v2 schema: the prune selection and delete, the ghost, stale-open and orphan
sweeps, the settled-result compaction, the idle archive, backend heartbeats, the export bound, the session projection
reads and the retained-worktree reads. Export and import come from ``SessionPortability`` (``_portability``).

Selection. The prune, count and archive verbs read the session graph once (``_session_graph.Graph``: every session,
the store-wide catalog the listings read) and apply the contract's filters over its nodes; the
counts, tokens, cost and provider filters read the live counts (``_session_rows.live_counts``) and one usage aggregate
for the nodes the other filters kept, so a selection is a constant number of statements whatever the store holds. The
idle archive applies its filters in its statement (``maintenance.idle_archive_rows``) and reads the graph only for the
chains of pinned rows that end by compression.

Deletes run in one write transaction through the shared delete engine (``delete_engine.retire_selected``): selected
rows are retired with an expiring fence, children detached, never cascaded; the post-commit purge runs after the
commit. A whole local conversation goes or stays together, and a compression ancestor stays while a continuation after
it stays.

``compact_settled_results`` ages a settled result from the first call that sees it settled: the call records each newly
settled turn's id with the time it first saw it (``state_meta`` key ``housekeeping.settled_compact_marks.v1``,
``{"through": <settled_at watermark>, "edge": [ids settled at the watermark], "marks": {turn_id: first_seen}}``), and a
later call compacts the marked results older than the retry horizon, one bounded batch per call; a turn behind the
watermark is never seen again. A ``steering`` outcome is never compacted.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Optional, Sequence

from persistence.authority.vocabulary import RETRY_HORIZON_S, STEERING
from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE, END_REASON_COMPRESSION
from persistence.core.conventions import stored_instant
from persistence.core.errors import ExportTooLarge
from persistence.core.identity import SessionId
from persistence.housekeeping.maintenance import (
    GHOST_SESSION_MIN_AGE, GHOST_SESSION_SOURCE, ORPHAN_REAP_END_REASON, PruneCandidate, PruneCriteria,
    PruneReclaimEstimate, PruneResult, SessionChangeWindow, TreeServeFacts,
)

from .. import sql_registry
from .._backend import register_repository, translated
from .._holder import WRITE_PATIENCE_S
from ..conversation._session_graph import (
    _ALL, _NODE_JOINS, _NODE_SELECT, NODE_COLUMNS, Graph, Node, newest_prefix, nodes,
)
from ..conversation._session_listing import ascii_lower, under
from ..conversation._session_rows import _SEGMENT_LIVE_COUNTS, live_counts, read_rows
from ..conversation.lineage import compression_component
from ..projections import rollup
from . import delete_engine, projections_maint
from ._portability import SessionPortability

__all__ = ["SQLiteV2SessionMaintenance"]

_MSG = "('message','observation','compaction')"
_MARKS_KEY = "housekeeping.settled_compact_marks.v1"
_COMPACT_MAX_ROWS = 64
_COMPACT_MAX_CHARS = 16 * 1024 * 1024
_WORKTREE_READ_BUSY_S = 2.0
_EPOCH_MAX = 4200000000


def _q(name: str, sql: str, *, reason: Optional[str] = None, expect: Optional[str] = None) -> str:
    return sql_registry.declare(f"maintenance.{name}", "maintenance", sql, reason=reason, expect=expect)


_IDS_REASON = "one row per id of the caller's bounded list (a JSON array); every probe is a primary-key or index seek"

_LEDGER_BUSY = _q("ledger_busy", """SELECT j.value FROM json_each(?1) j
    WHERE EXISTS (SELECT 1 FROM turns t WHERE t.session_id = j.value AND t.status != 'terminal')
       OR EXISTS (SELECT 1 FROM runs r WHERE r.session_id = j.value AND r.status != 'terminal')""",
    reason=_IDS_REASON, expect="SCAN j")
_LEASE_FACTS = _q("lease_facts", f"""SELECT j.value, {delete_engine.leased("j.value", "?2", "compaction")},
        {delete_engine.leased("j.value", "?2", "turn")}
    FROM json_each(?1) j""", reason=_IDS_REASON, expect="SCAN j")
# An expired guard on the session is reclaimed: holder cleared, fence counters kept.
_RECLAIM_LEASES = _q("reclaim_leases", """UPDATE leases SET holder = NULL, expires_at = NULL
    WHERE session_id IN (SELECT value FROM json_each(?1))
      AND resource = ?2 AND holder IS NOT NULL AND +expires_at <= ?3""",
    reason="the swept rows (a JSON array), each a primary-key seek", expect="SCAN j")
# The provider is the session's own (the rule ``sessions.get`` answers by), not the one that served its last call.
_WINNER = rollup._ROUTE_WINNER.replace("?1", "u.session_id")
_USAGE_TOTALS = _q("usage_totals", f"""WITH t(sid) AS (SELECT DISTINCT value FROM json_each(?1)),
    b(sid, abs_id) AS (SELECT u.session_id, MAX(u.id) FROM t CROSS JOIN usage u ON u.session_id = t.sid
                       WHERE u.entry = 'absolute' GROUP BY u.session_id)
    SELECT u.session_id, SUM(u.input_tokens + u.output_tokens), SUM(u.actual_cost_usd),
           SUM(u.estimated_cost_usd),
           COALESCE((SELECT w.billing_provider FROM usage w WHERE w.id = {_WINNER}),
                    (SELECT x.billing_provider FROM usage x INDEXED BY usage_session WHERE x.session_id = u.session_id
                     AND x.id >= COALESCE({_WINNER}, 0) AND x.entry IN ('call', 'absolute') AND {rollup._ACCOUNTED}
                     AND x.billing_provider IS NOT NULL ORDER BY x.id LIMIT 1))
    FROM t CROSS JOIN usage u ON u.session_id = t.sid
    WHERE u.id = (SELECT b.abs_id FROM b WHERE b.sid = u.session_id)
       OR (u.entry IN ('call', 'route') AND u.id > COALESCE((SELECT b.abs_id FROM b WHERE b.sid = u.session_id), 0))
    GROUP BY u.session_id""",
    reason="the usage rows of the filtered sessions only (a JSON array) by usage_session; the GROUP BY sorts those rows",
    expect="usage_session (session_id=?)")
# A row's stored size: its parts' inline bodies plus the payloads.db bodies its spilled parts name.
_STORED_BYTES = _q("stored_bytes", """WITH p(body, blob) AS (SELECT p.body, p.blob_sha256 FROM json_each(?1) j
        CROSS JOIN messages m ON m.session_id = j.value CROSS JOIN parts p ON p.message_id = m.id)
    SELECT COALESCE((SELECT SUM(COALESCE(length(CAST(body AS BLOB)), 0)) FROM p), 0)
         + COALESCE((SELECT SUM(x.size) FROM pl.payloads x WHERE x.sha256 IN (SELECT blob FROM p)), 0)""",
    reason="the selected sessions' parts (a JSON array) by the (session_id, seq) and (message_id, ordinal) keys, and "
           "their spilled bodies by the payloads primary key", expect="SCAN j")
_ALL_BYTES = _q("all_bytes", """SELECT COALESCE((SELECT SUM(COALESCE(length(CAST(body AS BLOB)), 0)) FROM parts), 0)
         + COALESCE((SELECT SUM(x.size) FROM pl.payloads x WHERE x.sha256 IN
                     (SELECT blob_sha256 FROM parts INDEXED BY parts_blob WHERE blob_sha256 IS NOT NULL)), 0)""",
    reason="the store-wide stored size the estimate reports (prune_advisor): one narrow pass over parts and the "
           "payloads they name", expect="SCAN parts")
_GHOSTS = _q("ghosts", f"""SELECT s.id FROM session_origins o INDEXED BY session_origins_source
    CROSS JOIN sessions s ON s.id = o.session_id
    WHERE o.source = ?1 AND s.title IS NULL AND s.ended_at IS NOT NULL AND s.created_at < ?2
      AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})
      AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.status != 'terminal')
      AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.id AND r.status != 'terminal')""")
_OPEN_OF_SOURCES = _q("open_of_sources", """SELECT s.id FROM sessions s INDEXED BY sessions_open
    CROSS JOIN session_origins o ON o.session_id = s.id
    WHERE s.ended_at IS NULL AND s.created_at < ?2 AND o.source IN (SELECT value FROM json_each(?1))""",
    reason="the open rows started before the cutoff (the sessions_open range), each a primary-key seek of its origin",
    expect="sessions_open")
_HEARTBEAT_OWNS = _q("heartbeat_owns", """SELECT j.value FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value
    WHERE EXISTS (SELECT 1 FROM backends h WHERE h.last_heartbeat >= ?2 AND h.started_at <= s.created_at + ?3)""",
    reason="the candidate rows (a JSON array) against the backends table (one row per live process)",
    expect="SCAN j")
# The store's commit counter on a connection (uncounted and unregistered, a PRAGMA): two reads on one connection agree
# only when no other connection committed in between.
_DATA_VERSION = "PRAGMA data_version"
_END_ORPHANS = _q("end_orphans", """UPDATE sessions SET ended_at = ?2, end_reason = ?3
    WHERE id IN (SELECT value FROM json_each(?1)) AND ended_at IS NULL""",
    reason="the swept rows (a JSON array)", expect="SCAN json_each")
_RECLAIM_EXPIRING = _q("reclaim.expiring", "DELETE FROM receipts WHERE expiring = 1 AND created_at < ?1")
_RECLAIM_TURNS = _q("reclaim.turns", """DELETE FROM receipts
    WHERE key >= 'turn_tombstone:' AND key < 'turn_tombstone;' AND kind = 'turn_tombstone' AND created_at < ?1""")
# An admission's interrupted-steer evidence goes with its turn tombstone (main 85d6126a2dd): the key L1 stores by
# admission id, which the tombstone's key carries after 'turn_tombstone:'.
# The key index is named, so a small analyzed state_meta never turns the keyed delete into a scan.
_RECLAIM_STEER = _q("reclaim.steer_evidence", """DELETE FROM state_meta INDEXED BY sqlite_autoindex_state_meta_1 WHERE key IN (
    SELECT 'gateway.steer_evidence.v1.' || substr(r.key, 16) FROM receipts r
    WHERE r.key >= 'turn_tombstone:' AND r.key < 'turn_tombstone;' AND r.kind = 'turn_tombstone' AND r.created_at < ?1)""")
_RECLAIM_RUNS = _q("reclaim.runs", """DELETE FROM receipts
    WHERE key >= 'run_tombstone:' AND key < 'run_tombstone;' AND kind = 'run_tombstone' AND created_at < ?1""")
_ARCHIVE_AUTO = _q("archive_auto", """INSERT INTO session_views(principal_id, session_id, archived, updated_at)
    SELECT s.owner_principal_id, s.id, 'auto', ?2 FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value WHERE true
    ON CONFLICT(session_id, principal_id) DO UPDATE SET archived = COALESCE(session_views.archived, 'auto'),
        updated_at = excluded.updated_at""", reason=_IDS_REASON, expect="SEARCH s USING PRIMARY KEY (id=?)")
_HEARTBEAT = _q("heartbeat", """INSERT INTO backends(id, profile, pid, host, started_at, last_heartbeat)
    VALUES (?1, ?2, ?3, ?4, ?5, ?6)
    ON CONFLICT(id) DO UPDATE SET profile = excluded.profile, pid = excluded.pid, host = excluded.host,
        started_at = excluded.started_at, last_heartbeat = excluded.last_heartbeat""")
_CLEAR_HEARTBEAT = _q("heartbeat.clear", "DELETE FROM backends WHERE id = ?1")
# ?1 a session id; any other id counts nothing.
_EXPORT_COUNT = _q("export_count", f"""SELECT COUNT(*) FROM (SELECT 1 FROM messages
    WHERE session_id = (SELECT s.id FROM sessions s WHERE s.id = ?1)
      AND seq >= ?2 AND seq < ?3 AND kind IN {_MSG} LIMIT ?4 + 0)""",
    reason="counts at most the bound plus one of one row's entries (LIMIT), read by the (session_id, seq) key; the "
           "row's session is one primary-key seek",
    expect="sqlite_autoindex_messages_1 (session_id=? AND seq>? AND seq<?)")
from .projections_maint import bump_session_projection_revision
from .state_meta import _GET as _MARKS, _SET as _MARKS_SET
_SETTLED = _q("settled", """SELECT id, settled_at FROM turns
    WHERE status = 'terminal' AND settled_at >= ?1 AND outcome IS NOT ?2 AND result_text IS NOT NULL ORDER BY id""",
    reason="the settled-result sweep reads the turns settled at or past its watermark from the sc3_settled_cover "
           "partial index (terminal turns holding a result; covering, though SQLite 3.44.6 plans it without saying "
           "so), then sorts them by id, the order its caller persists",
    expect="INDEX sc3_settled_cover (settled_at>?)")
_RESULT_SIZES = _q("result_sizes", """SELECT t.id, length(t.result_text) FROM json_each(?1) j
    CROSS JOIN turns t ON t.id = j.value WHERE t.status = 'terminal' AND t.outcome IS NOT ?2""",
    reason=_IDS_REASON, expect="SCAN j")
_RESULTS = _q("results", """SELECT t.id, t.result_text FROM json_each(?1) j CROSS JOIN turns t ON t.id = j.value
    WHERE t.status = 'terminal' AND t.outcome IS NOT ?2""", reason=_IDS_REASON, expect="SCAN j")
_COMPACT = _q("compact_result", "UPDATE turns SET result_text = ?2 WHERE id = ?1 AND status = 'terminal'")
_TREE_LIVE = _q("tree_live", f"""SELECT 1 FROM json_each(?1) j
    WHERE EXISTS (SELECT 1 FROM turns t WHERE t.session_id = j.value AND t.status != 'terminal')
       OR (?2 = 0 AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = j.value AND m.kind IN {_MSG}))
    LIMIT 1""", reason=_IDS_REASON, expect="SCAN j")
# The gateway's own records that it still acts in a session: an active /loop, /heartbeat or /goal row (status
# ``active`` when absent or not JSON), under the plain ``<kind>:<id>`` state_meta keys or in ``automations``.
_TREE_AUTOMATIONS = _q("tree_automations", """SELECT 1 FROM json_each(?1) j CROSS JOIN state_meta m
    ON m.key IN ('loop:' || j.value, 'heartbeat:' || j.value, 'goal:' || j.value)
    WHERE json_valid(m.value) = 0 OR COALESCE(json_extract(m.value, '$.status'), 'active') = 'active'
    UNION ALL
    SELECT 1 FROM json_each(?1) j CROSS JOIN automations a ON a.subject = j.value AND a.kind IN ('loop', 'heartbeat', 'goal')
    WHERE CASE WHEN a.status IS NOT NULL THEN a.status = 'active'
               WHEN json_valid(a.state_text) = 0 THEN 1
               ELSE COALESCE(json_extract(a.state_text, '$.status'), 'active') = 'active' END
    LIMIT 1""", reason=_IDS_REASON, expect="SCAN j")
# Every session's stored cells, as ``sessions.catalog`` reads them (its rows, columns and names, so a cell that is not
# valid UTF-8 fails the read as the catalog's does), without the message tail, rollup and count probe the catalog adds.
_CELLS = NODE_COLUMNS[:-4]
_SESSION_CELLS = _q("session_cells", f"""WITH q({', '.join(_CELLS)}) AS (SELECT {_NODE_SELECT} FROM {_ALL} {_NODE_JOINS})
    SELECT * FROM q""",
    reason="the retained-tree reads and the orphan sweep read every session once (O(sessions) narrow rows, the "
           "store-wide pass these verbs make); per row every join is a primary-key or index seek",
    expect="SEARCH s USING PRIMARY KEY (id=?)")
_ID, _ENDED, _CHAT, _CWD = (_CELLS.index(c) for c in ("id", "ended_at", "chat_id", "cwd"))
# The pinned rows (the owner's view, as ``sessions.catalog`` joins it), each with whether it ends by compression (?1).
_PINNED_ROWS = _q("pinned_rows", """SELECT s.id, s.end_reason IS ?1 FROM session_views v
    CROSS JOIN sessions s ON s.id = v.session_id
    WHERE v.pinned = 1 AND v.principal_id = s.owner_principal_id""",
    reason="the view rows (at most one per session and person, no index on the pin), each a primary-key seek of its "
           "session", expect="SCAN v")
# The count and idle-archive selections (a reader: projections.db attached) share one view of the store: ``g``, every
# session with its cells. ``_UNRECENT`` holds when a row's trusted activity stamp and rollup message time are both
# before the cutoff ?1: a row failing it can never have a recency before ?1. The tail is the session's log past its
# rollup head (a seq is at least 1, so a head of 0 or less reads the whole log). Recency, rollup and effective-end rules
# are those of ``sessions.catalog``.
_ROWS = """g(id, started, title, ended_at, end_reason, owner) AS (
        SELECT id, created_at, title, ended_at, end_reason, owner_principal_id FROM sessions)"""
_JOINS = """FROM g
    LEFT JOIN session_runtime r ON r.session_id = g.id
    LEFT JOIN session_views v ON v.session_id = g.id AND v.principal_id = g.owner
    LEFT JOIN pj.session_rollup ru ON ru.session_id = g.id"""
_TAIL = f"""(SELECT MAX(t.created_at) FROM messages t
         WHERE t.session_id = g.id AND t.seq > COALESCE(ru.head_seq, 0)
           AND t.seq < 4611686018427387904 AND t.kind IN {_MSG}
           AND t.created_at BETWEEN 0 AND {_EPOCH_MAX})"""
_UNRECENT = f"""NOT (IFNULL(r.activity_at BETWEEN MAX(?1, 0) AND {_EPOCH_MAX}, 0)
               OR IFNULL(ru.last_msg_at BETWEEN MAX(?1, 0) AND {_EPOCH_MAX}, 0))"""
_SELECTION_REASON = ("the count and idle-archive verbs read every session once (O(sessions) narrow rows, the "
                     "store-wide pass these verbs make); per row every join is a primary-key or index seek, and the "
                     "message tail of each row the recency cutoff keeps is the range past its rollup watermark")
_TAIL_SEEK = "sqlite_autoindex_messages_1 (session_id=? AND seq>? AND seq<?)"   # the tail is a key range, never a walk


def _trusted(cell: str) -> str:
    """``cell`` when it is in the stored-instant trust window, else NULL (``_epoch``'s rule on a STRICT REAL)."""
    return f"CASE WHEN {cell} BETWEEN 0 AND {_EPOCH_MAX} THEN {cell} END"


# The count selection: the cells the count filters read (no workspace prefix, no fork markers). The pinned rows (they
# seed the kept chains) are always read; of the others, with ?1 a recency cutoff the verb requires a recency before only
# the ``_UNRECENT`` ones, with ?2 only the ended (1) or open (0) ones (``Node.ended_at``), with ?3 only that source
# (``Node.source``) and with ?4 only the archived (1) or unarchived (0) ones; NULL leaves that filter off. ``select``
# applies every filter again. Each filter is its own top-level WHERE term (a pinned row passes every term), so SQLite
# can test it as soon as the joins its cells come from are done; one OR around all of them (same rows) measured about
# 0.6 ms slower per call on the 5,443-session fixture, with every filter off. The last column (``_MOVED``) says whether
# a row passes the filters ``select`` applies next: with ?5 only pinned rows; with ?6 (the compression end reason) and
# ?7 (the bot chat title) only lineage tips; with ?8 and ?9 only rows started before or from the bound; with ?10, ?11
# and ?12 only rows of that end reason, user and chat. A row failing it is still read (its cells decode, and fail, as
# before) but its message tail is not, and ``_Selection`` drops it. ``select`` is what decodes a stored instant (and
# warns about one outside the trust window), so a row holding such a cell (``_DIRTY``) passes the ?8 to ?12 terms:
# only rows ``select`` rejects without a warning are dropped (the ?5 to ?7 filters run before any decode). A session is its own root and tip, so
# ``sid`` is its id, ``seg``, ``next_start`` and ``next_seq`` NULL and ``first_seq`` 1: the cells ``Node`` reads.
_DIRTY = f"(r.activity_at NOT BETWEEN 0 AND {_EPOCH_MAX} OR g.started NOT BETWEEN 0 AND {_EPOCH_MAX})"
_MOVED = f"""((?5 IS NULL OR v.pinned = 1)
      AND (?6 IS NULL OR v.pinned = 1 OR NOT (g.end_reason IS ?6 OR IFNULL(g.title, '') = ?7))
      AND (?8 IS NULL OR v.pinned = 1 OR {_DIRTY} OR g.started < ?8)
      AND (?9 IS NULL OR v.pinned = 1 OR {_DIRTY} OR g.started >= ?9)
      AND (?10 IS NULL OR v.pinned = 1 OR {_DIRTY} OR g.end_reason = ?10)
      AND (?11 IS NULL OR v.pinned = 1 OR {_DIRTY} OR o.user_id = ?11)
      AND (?12 IS NULL OR v.pinned = 1 OR {_DIRTY} OR o.chat_id = ?12))"""
_SELECTION_COLUMNS = (
    "id", "sid", "seg", "first_seq", "started", "title", "ended_at", "end_reason", "next_start", "next_seq", "source",
    "user_id", "chat_id", "pinned", "archived", "hidden", "activity_at", "tail_msg_at", "rollup_msg_at", "moved",
)
_SELECTION_CELLS = f"""g.id, g.id, NULL, 1, g.started, g.title, g.ended_at, g.end_reason, NULL, NULL,
        o.source, o.user_id, o.chat_id, v.pinned, v.archived, v.hidden, r.activity_at,
        CASE WHEN {_MOVED} THEN {_TAIL} END, {_trusted("ru.last_msg_at")}, {_MOVED}"""
_SELECTION_WHERE = f"""(?1 IS NULL OR v.pinned = 1 OR {_UNRECENT})
      AND (?2 IS NULL OR v.pinned = 1 OR (g.ended_at IS NOT NULL) = ?2)
      AND (?3 IS NULL OR v.pinned = 1 OR IFNULL(o.source, '') = ?3)
      AND (?4 IS NULL OR v.pinned = 1 OR (v.archived IS NOT NULL) = ?4)"""
_SELECTION = _q("selection_nodes", f"""WITH {_ROWS}
    SELECT {_SELECTION_CELLS}
    {_JOINS}
    LEFT JOIN session_origins o ON o.session_id = g.id
    WHERE {_SELECTION_WHERE}""",
    reason=_SELECTION_REASON, expect=_TAIL_SEEK)
# The same selection over the pinned rows only (a pinned-only count): read from the view rows, never every session.
_PINNED_G = """g(id, started, title, ended_at, end_reason, owner) AS (
        SELECT s.id, s.created_at, s.title, s.ended_at, s.end_reason, s.owner_principal_id FROM session_views pv
        CROSS JOIN sessions s ON s.id = pv.session_id WHERE pv.pinned = 1 AND pv.principal_id = s.owner_principal_id)"""
_SELECTION_PINNED = _q("selection_nodes.pinned", f"""WITH {_PINNED_G}
    SELECT {_SELECTION_CELLS}
    {_JOINS}
    LEFT JOIN session_origins o ON o.session_id = g.id
    WHERE {_SELECTION_WHERE}""",
    reason="the view rows (at most one per session and person, no index on the pin), each a primary-key seek of its "
           "session; per pinned row every join is a primary-key or index seek and its message tail a key range",
    expect=_TAIL_SEEK)
# The state.db form (a delete's selection, read the way its writer reads: no projections.db rollup, so the tail is the
# row's whole message log, as ``sessions.catalog.writer`` reads it).
_STATE_JOINS = _JOINS.replace("LEFT JOIN pj.session_rollup ru ON ru.session_id = g.id",
                              "LEFT JOIN (SELECT NULL AS head_seq, NULL AS last_msg_at) ru ON 0")
_SELECTION_STATE = _q("selection_nodes.writer", f"""WITH {_ROWS}
    SELECT {_SELECTION_CELLS}
    {_STATE_JOINS}
    LEFT JOIN session_origins o ON o.session_id = g.id
    WHERE {_SELECTION_WHERE}""",
    reason=_SELECTION_REASON.replace("past its rollup watermark", "(its whole log: no rollup on state.db)"),
    expect=_TAIL_SEEK)
# The rows ``select`` decides in Python (``_COUNT_SPLIT``): pinned rows and the rows a pinned compression chain can
# reach (``pc``, every row linked below a compression-ended one: a superset of the chains), rows holding a stored
# instant outside the trust window (they warn), and rows holding a text cell that is not printable ASCII (Python
# decodes them, so a cell that is not valid UTF-8 fails the count as before; ASCII compares the same in SQL and Python).
_TEXT_CELLS = """(g.id || IFNULL(g.title, '') || IFNULL(g.end_reason, '') || IFNULL(o.source, '') || IFNULL(o.user_id, '')
            || IFNULL(o.chat_id, ''))"""
# GLOB reads a text value up to its first NUL, so a NUL byte (found in the value's bytes) routes the row too.
_PY_ROW = f"""(IFNULL(v.pinned, 0) = 1 OR IFNULL({_DIRTY}, 0) OR g.id IN pc
        OR {_TEXT_CELLS} GLOB '*[^ -~]*' OR instr(CAST({_TEXT_CELLS} AS BLOB), x'00') > 0)"""
_RECENCY = f"""COALESCE(NULLIF(MAX(IFNULL(r.activity_at, -1), IFNULL({_TAIL}, -1),
                               IFNULL({_trusted("ru.last_msg_at")}, -1)), -1), g.started)"""
# The count: the selection's rows split in one statement. The rows ``_PY_ROW`` names come back as selection rows (the
# ``_SELECTION`` columns, ``select`` filters them); every other row is a clean unpinned row of printable ASCII cells, and
# for those the statement applies every filter ``select`` would (the moved terms, then ?13 the recency cutoff with the
# orphan-reap rule, ?14 the recency floor; the recency is ``_Slim.last_active`` on in-window cells) and returns their
# number in one last row whose id is NULL. ?15 is the compression end reason, ?16 the orphan-reap end reason.
_COUNT_SPLIT = _q("selection_count", f"""WITH {_ROWS},
    pc(id) AS (SELECT s.id FROM session_views pv CROSS JOIN sessions s ON s.id = pv.session_id
               WHERE pv.pinned = 1 AND pv.principal_id = s.owner_principal_id AND s.end_reason = ?15
               UNION
               SELECT k.session_id FROM pc CROSS JOIN sessions p ON p.id = pc.id
               CROSS JOIN links k INDEXED BY links_from ON k.from_session_id = pc.id WHERE p.end_reason = ?15),
    x(id, py, hit) AS MATERIALIZED (
        SELECT g.id, {_PY_ROW},
            CASE WHEN {_PY_ROW} THEN 0 ELSE {_MOVED}
                AND (?13 IS NULL OR ({_RECENCY} < ?13 AND (g.end_reason IS NOT ?16 OR g.ended_at < ?13)))
                AND (?14 IS NULL OR {_RECENCY} >= ?14) END
        {_JOINS}
        LEFT JOIN session_origins o ON o.session_id = g.id
        WHERE {_SELECTION_WHERE})
    SELECT {_SELECTION_CELLS}
    {_JOINS.replace("FROM g", "FROM x CROSS JOIN g ON g.id = x.id", 1)}
    LEFT JOIN session_origins o ON o.session_id = g.id
    WHERE x.py
    UNION ALL
    SELECT NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        NULL, COUNT(*) FROM x WHERE NOT x.py AND x.hit""",
    reason=_SELECTION_REASON + "; the rows the filters keep are held once (id and two flags) and the few rows select "
           "decides are read again by primary key; the pinned chains walk links_from below the pinned rows only",
    expect=_TAIL_SEEK)
# The workspace cells of the ids ?1 (a JSON array): the newest prefix row of each, as ``sessions.nodes`` joins it.
_WORKSPACE = _q("workspace_cells", f"""SELECT j.value, x.cwd, x.git_branch, x.model FROM json_each(?1) j
    LEFT JOIN prefixes x ON x.sha256 = {newest_prefix("j.value")}""",
    reason=_IDS_REASON, expect="SCAN j")
# Every session a compression edge can reach below the ids ?1 (them included): the closed graph a whole-lineage
# selection and its delete read (a node's continued parent is always its link's parent, and only a compression-ended
# parent has one).
_LINEAGE_DOWN = _q("lineage_down", """WITH RECURSIVE d(id) AS (
        SELECT value FROM json_each(?1)
        UNION
        SELECT k.session_id FROM d CROSS JOIN sessions p ON p.id = d.id
        CROSS JOIN links k INDEXED BY links_from ON k.from_session_id = d.id WHERE p.end_reason = ?2)
    SELECT id FROM d""",
    reason="the ids of a bounded list (a JSON array) and the rows linked below its compression-ended members, each a "
           "primary-key seek and a links_from range", expect="links_from (from_session_id=?")
# Whether a prune's tombstone reclaim (``_reclaim_tombstones``) has anything to delete at cutoff ?1.
_RECLAIM_OWED = _q("reclaim_owed", """SELECT EXISTS (SELECT 1 FROM receipts WHERE expiring = 1 AND created_at < ?1)
    OR EXISTS (SELECT 1 FROM receipts WHERE key >= 'turn_tombstone:' AND key < 'turn_tombstone;'
               AND kind = 'turn_tombstone' AND created_at < ?1)
    OR EXISTS (SELECT 1 FROM receipts WHERE key >= 'run_tombstone:' AND key < 'run_tombstone;'
               AND kind = 'run_tombstone' AND created_at < ?1)""",
    reason="the expiring fences by receipts_expiring and the tombstone key ranges the reclaim itself deletes from, "
           "each stopping at its first row past the horizon", expect="receipts_expiring")
# The idle-archive selection, its filters in SQL: per pinned or candidate row its id, start, pin (NULL unpinned, else
# whether the row ends by compression, ``Node.end_reason``, so its chain reaches continuations), whether it passes the
# filters other than recency and pins (not archived, a tip not ended by compression, no hidden bot chat), its recency
# (``Node.last_active``: the newest trusted stamp, else a trusted start) and its activity stamp when outside the trust
# window (the row ``Node.last_active`` warns about). ?2 is the compression end reason, ?3 the bot chat title.
_IDLE_CONSIDERED = """v.archived IS NULL AND g.end_reason IS NOT ?2
           AND NOT (IFNULL(v.hidden, 0) = 1 AND IFNULL(g.title, '') = ?3)"""
# The recency compare is the statement's too (``due``): a row neither pinned, due, without a recency, nor holding an
# activity stamp the loop warns about is never returned (the loop would only have skipped it). The rows are
# materialised once so each row's recency (its message tail) is read once.
_IDLE_ROWS = _q("idle_archive_rows", f"""WITH {_ROWS},
    c(id, started, pin, considered, recency, corrupt, pinned) AS MATERIALIZED (
        SELECT g.id, g.started, CASE WHEN v.pinned = 1 THEN g.end_reason IS ?2 END,
            {_IDLE_CONSIDERED},
            COALESCE(NULLIF(MAX(IFNULL({_trusted("r.activity_at")}, -1), IFNULL({_TAIL}, -1),
                                IFNULL({_trusted("ru.last_msg_at")}, -1)), -1), {_trusted("g.started")}),
            CASE WHEN r.activity_at NOT BETWEEN 0 AND {_EPOCH_MAX} THEN r.activity_at END, IFNULL(v.pinned, 0) = 1
        {_JOINS}
        WHERE v.pinned = 1 OR ({_IDLE_CONSIDERED} AND {_UNRECENT}))
    SELECT id, started, pin, considered, recency, corrupt, recency < ?1 FROM c
    WHERE pinned OR recency IS NULL OR recency < ?1 OR corrupt IS NOT NULL
    ORDER BY IFNULL({_trusted("started")}, 0)""",
    reason=_SELECTION_REASON + "; the result sorts the kept rows by trusted start", expect=_TAIL_SEEK)


# ------------------------------------------------------------------ the prune selection

def _before(at: Optional[float], cutoff: float) -> bool:
    return at is not None and at < cutoff


def _contains(value: Optional[str], needle: str) -> bool:
    return ascii_lower(needle) in ascii_lower(value or "")


class _Facts:
    """The lazily read per-node facts some filters need beyond the node: live counts, usage aggregates, chat type."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._writer = getattr(conn, "file", "read") != "read"
        self.counts: dict[str, dict[str, int]] = {}
        self.usage: dict[str, tuple[int, Optional[float], Optional[float], Optional[str]]] = {}
        self.chat_type: dict[str, Optional[str]] = {}

    def load_counts(self, found: Sequence[Node]) -> None:
        missing = [n for n in found if n.id not in self.counts]
        if not missing:
            return
        if not self._writer:
            self.counts.update(live_counts(self._conn, missing))
            return
        # A state.db writer has no projections.db attached: every row's counts from its own seq range, exactly.
        for sid, count, tools in self._conn.execute(_SEGMENT_LIVE_COUNTS, (json.dumps([n.id for n in missing]),)):
            self.counts[sid] = {"message_count": int(count), "tool_call_count": int(tools)}

    def load_usage(self, found: Sequence[Node]) -> None:
        missing = [n for n in found if n.id not in self.usage]
        if not missing:
            return
        by_key = {n["sid"]: n.id for n in missing}
        for n in missing:
            self.usage[n.id] = (0, None, None, None)
        for sid, tokens, actual, estimated, provider in self._conn.execute(_USAGE_TOTALS,
                                                                                 (json.dumps(sorted(by_key)),)):
            if (key := by_key.get(sid)) is not None:
                self.usage[key] = (int(tokens or 0), actual, estimated, provider)

    def load_rows(self, found: Sequence[Node]) -> None:
        missing = [n.id for n in found if n.id not in self.chat_type]
        if missing:
            for row in read_rows(self._conn, missing):
                self.chat_type[row["id"]] = row["chat_type"]

    def message_count(self, node: Node) -> int:
        return self.counts.get(node.id, {}).get("message_count", 0)

    def tool_calls(self, node: Node) -> int:
        return self.counts.get(node.id, {}).get("tool_call_count", 0)

    def tokens(self, node: Node) -> int:
        return self.usage.get(node.id, (0,))[0]

    def cost(self, node: Node) -> float:
        _tokens, actual, estimated, _provider = self.usage.get(node.id, (0, None, None, None))
        return float(actual if actual is not None else estimated if estimated is not None else 0.0)

    def provider(self, node: Node) -> str:
        return (self.usage.get(node.id, (0, None, None, None))[3] or "").lower()


def _cutoffs(older_than_days: Optional[float], criteria: PruneCriteria) -> dict[str, Any]:
    """The criteria as a filter dict, the legacy age window translated into ``last_active_before``."""
    filters = dataclasses.asdict(criteria)
    if (older_than_days is not None and filters.get("last_active_before") is None
            and filters.get("started_before") is None):
        if older_than_days < 0:
            raise ValueError(f"older_than_days must be >= 0, got {older_than_days!r}: a negative retention builds a "
                             "future cutoff that matches every ended session.")
        filters["last_active_before"] = time.time() - older_than_days * 86400
    return filters


_CHEAP: tuple[tuple[str, str, Callable[[Node, Any], bool]], ...] = (
    ("last_active_before", "notnone", lambda n, v: (_before(n.last_active(), v)
                                                     and (n.end_reason != ORPHAN_REAP_END_REASON
                                                          or _before(n.ended_at, v)))),
    ("last_active_after", "notnone", lambda n, v: (at := n.last_active()) is not None and at >= v),
    ("started_before", "notnone", lambda n, v: n.started < v),
    ("started_after", "notnone", lambda n, v: n.started >= v),
    ("source", "truthy", lambda n, v: n.source == v),
    ("title_like", "truthy", lambda n, v: _contains(n["title"], v)),
    ("end_reason", "truthy", lambda n, v: n.end_reason == v),
    ("cwd_prefix", "truthy", lambda n, v: under(n["cwd"], v)),
    ("model_like", "truthy", lambda n, v: _contains(n["model"], v)),
    ("user_id", "truthy", lambda n, v: n["user_id"] == v),
    ("chat_id", "truthy", lambda n, v: n["chat_id"] == v),
    ("branch_like", "truthy", lambda n, v: _contains(n["git_branch"], v)),
)
_COUNTED: tuple[tuple[str, Callable[[_Facts, Node, Any], bool]], ...] = (
    ("min_messages", lambda f, n, v: f.message_count(n) >= v),
    ("max_messages", lambda f, n, v: f.message_count(n) <= v),
    ("min_tool_calls", lambda f, n, v: f.tool_calls(n) >= v),
    ("max_tool_calls", lambda f, n, v: f.tool_calls(n) <= v),
)
_USED: tuple[tuple[str, Callable[[_Facts, Node, Any], bool]], ...] = (
    ("min_tokens", lambda f, n, v: f.tokens(n) >= v),
    ("max_tokens", lambda f, n, v: f.tokens(n) <= v),
    ("min_cost", lambda f, n, v: f.cost(n) >= v),
    ("max_cost", lambda f, n, v: f.cost(n) <= v),
    ("provider", lambda f, n, v: f.provider(n) == str(v).lower()),
)


def _applies(value: Any, when: str) -> bool:
    return value is not None if when == "notnone" else bool(value)


def pinned_kept(graph: Graph | _Selection) -> set[str]:
    """The pinned rows and the continuations their pinned segment covers."""
    return _chains(graph, [n.id for n in graph.values() if n["pinned"]])


def _chains(graph: Graph | _Selection, pinned: Sequence[str]) -> set[str]:
    """``pinned`` and the continuations their pinned segment covers, the chains read through ``graph``."""
    kept: set[str] = set()
    graph.prefetch(pinned)
    for sid in pinned:
        kept.update(graph.chain_members(sid))
    return kept


def _epoch(value: Any, sid: str, field: str) -> Optional[float]:
    """``stored_instant(value).timestamp()`` without building the instant for an in-window number (the stored cells
    are STRICT REALs); any other value takes ``stored_instant`` itself, warning included."""
    if value.__class__ is float and 0.0 <= value <= _EPOCH_MAX:
        return value
    instant = stored_instant(value, session_id=sid, field=field)
    return None if instant is None else instant.timestamp()


def _in_window(value: Any) -> bool:
    return value.__class__ is float and 0.0 <= value <= _EPOCH_MAX


def _clean(node: Node) -> bool:
    """A row ``_DIRTY`` does not hold: its start and any activity stamp inside the trust window (STRICT REALs)."""
    cells = node.cells
    return _in_window(cells["started"]) and (cells["activity_at"] is None or _in_window(cells["activity_at"]))


class _Slim(Node):
    """A node of ``maintenance.selection_nodes``: the cells the count filters read, with the recency
    rules of :class:`Node` (same trust window and fallbacks) evaluated without an instant per cell."""

    @property
    def started(self) -> float:
        epoch = _epoch(self.cells["started"], self.id, "started_at")
        return 0.0 if epoch is None else epoch

    def last_active(self) -> Optional[float]:
        cells, sid = self.cells, self.id
        stamps = [value for value in (cells["activity_at"], cells["tail_msg_at"], cells["rollup_msg_at"])
                  if value is not None and _epoch(value, sid, "last_active") is not None]
        if stamps:
            return float(max(stamps))
        return _epoch(cells["started"], sid, "started_at")


def _flag(value: Optional[bool]) -> Optional[int]:
    return None if value is None else int(value)


def _bound(value: Any) -> Optional[float]:
    """A start bound SQLite compares as ``select`` does: a float but NaN, or an int it can bind; else off."""
    if isinstance(value, float):
        return value if value == value else None
    return value if isinstance(value, int) and -(1 << 63) <= value < (1 << 63) else None


def _text(value: Any) -> Optional[str]:
    """A text filter ``select`` applies (a non-empty str) that binds as the same text; else off."""
    if not isinstance(value, str) or not value:
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:                      # a lone surrogate: no stored text equals it
        return None
    return value


def _selection_params(cutoff: Optional[float], ended: Optional[bool], source: Optional[str], archived: Optional[bool],
                      pinned_only: bool, criteria: PruneCriteria) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """The ?1 to ?12 of ``_SELECTION`` (and its forms) and the ?8 to ?12 among them."""
    tips = bool(criteria.lineage_tips_only)
    # A filter ``select`` applies before these can raise on a row (a bound or needle of another type): then the
    # ?8 to ?12 terms stay off, so every row it raised on is still selected.
    numbers = (criteria.last_active_before, criteria.last_active_after, criteria.started_before,
               criteria.started_after)
    safe = (all(v is None or isinstance(v, (int, float)) for v in numbers)
            and (not criteria.title_like or isinstance(criteria.title_like, str)))
    later = ((_bound(criteria.started_before), _bound(criteria.started_after), _text(criteria.end_reason),
              _text(criteria.user_id), _text(criteria.chat_id)) if safe else (None,) * 5)
    # A source that cannot bind as the same text (a lone surrogate) stays off here; ``select`` still applies it.
    params = (cutoff, _flag(ended), _text(source), _flag(archived), 1 if pinned_only else None,
              END_REASON_COMPRESSION if tips else None, CANONICAL_BOT_CHAT_TITLE if tips else None, *later)
    return params, later


class _Selection:
    """The count verbs' view of the store: the nodes that can match as :class:`_Slim` rows (one
    narrow statement; with ``cutoff`` only the pinned rows and those whose recency can fall before it, see
    ``_SELECTION``), and the compression chains of pinned rows read from the full nodes on demand (a lazy
    :class:`Graph`: the rows those chains reach)."""

    def __init__(self, conn: Any, cutoff: Optional[float], *, ended: Optional[bool] = None, source: Optional[str] = None,
                 archived: Optional[bool] = None, pinned_only: bool = False,
                 criteria: PruneCriteria = PruneCriteria(), rows: Optional[Iterable[Sequence[Any]]] = None) -> None:
        params, later = _selection_params(cutoff, ended, source, archived, pinned_only, criteria)
        tips = params[5] is not None
        if rows is None:
            # The statement: the state.db form on a writer (or a reader read as one), the pinned rows alone for a
            # pinned-only selection, else every session.
            statement = (_SELECTION_STATE if getattr(conn, "file", "read") != "read"
                         else _SELECTION_PINNED if pinned_only else _SELECTION)
            rows = conn.execute(statement, params)
        self.by_id = {row[0]: _Slim(dict(zip(_SELECTION_COLUMNS, row))) for row in rows if row[-1]}
        self._lineage = Graph.lazy(conn)
        # The moved filters the statement applied exactly to every unpinned row whose stored instants are in the trust
        # window (``_MOVED`` exempts pinned rows, and dirty ones from the start, end-reason, user and chat terms):
        # ``select`` does not apply them again to such a row.
        self.applied: dict[str, Any] = {name: value for name, value in (
            ("pinned_only", True if pinned_only else None), ("lineage_tips_only", True if tips else None),
            ("started_before", later[0]), ("started_after", later[1]), ("end_reason", later[2]), ("user_id", later[3]),
            ("chat_id", later[4])) if value is not None}

    def values(self) -> Iterable[Node]:
        return self.by_id.values()

    def prefetch(self, ids: Iterable[str]) -> None:
        self._lineage.prefetch(ids)

    def chain_members(self, sid: str) -> list[str]:
        return self._lineage.chain_members(sid)


# The filters a selection reads from a node beyond ``_SELECTION_COLUMNS`` (the workspace prefix): those take the full
# catalog.
_PREFIX_FILTERS = ("cwd_prefix", "model_like", "branch_like")


def _narrow(older_than_days: Optional[float], criteria: PruneCriteria) -> tuple[PruneCriteria, bool, Optional[float]]:
    """``criteria`` with the age window resolved once (the selection and its filters then share one cutoff), whether a
    count can read ``_Selection`` (no filter reads the workspace prefix), and the ``last_active_before`` bound every
    match must meet (None: every row is read)."""
    filters = _cutoffs(older_than_days, criteria)
    before = filters.get("last_active_before")
    resolved = dataclasses.replace(criteria, last_active_before=before)
    return resolved, not any(filters.get(name) for name in _PREFIX_FILTERS), None if before is None else float(before)


def _selection(conn: Any, cutoff: Optional[float], source: Optional[str], criteria: PruneCriteria,
               ended: Optional[bool], pinned_only: bool = False) -> _Selection:
    """The ``_Selection`` of a ``select`` call with ``ended``, ``source``, ``criteria`` (resolved by ``_narrow``) and
    ``pinned_only``: the ended, source, archived, pin, lineage-tip, start, end-reason, user and chat filters ``select``
    applies are applied in its statement too."""
    return _Selection(conn, cutoff, ended=None if criteria.include_open else ended, source=source or None,
                      archived=criteria.archived if isinstance(criteria.archived, bool) else None,
                      pinned_only=pinned_only, criteria=criteria)


def select(graph: Graph | _Selection, facts: _Facts, older_than_days: Optional[float], source: Optional[str],
           criteria: PruneCriteria, *, whole_lineages: bool = False, ended: Optional[bool] = True,
           pinned_only: bool = False, refine: Optional[Callable[[list[Node]], list[Node]]] = None) -> list[Node]:
    """The nodes the prune filters match. ``ended`` True keeps ended rows (the prune), False open rows only, None both
    (``include_open``); ``whole_lineages`` keeps a compression ancestor out while a continuation after it is unmatched;
    ``refine`` filters the rows the node filters kept before any fact is read (``_matched``'s workspace filters)."""
    filters = _cutoffs(older_than_days, criteria)
    if source:
        filters["source"] = source
    if filters.get("include_open"):
        ended = None
    include_pinned = bool(filters.get("include_pinned")) or pinned_only
    kept = set() if include_pinned else pinned_kept(graph)
    cheap = [(name, fn) for name, when, fn in _CHEAP if _applies(filters.get(name), when)]
    # The filters the selection's statement already applied with the very value this call filters on
    # (``_Selection.applied``) hold for every clean unpinned row it returned: not applied again to such a row.
    wanted = {**filters, "pinned_only": True if pinned_only else None,
              "lineage_tips_only": True if filters.get("lineage_tips_only") else None}
    applied = {name for name, value in getattr(graph, "applied", {}).items() if wanted.get(name) is value}
    trusted_cheap = [(name, fn) for name, fn in cheap if name not in applied]
    found = []
    for node in graph.values():
        if ended is True and node.ended_at is None or ended is False and node.ended_at is not None:
            continue
        if node.id in kept:
            continue
        settled = bool(applied) and not node["pinned"] and _clean(node)
        if pinned_only and not node["pinned"] and not (settled and "pinned_only" in applied):
            continue
        if (filters.get("lineage_tips_only") and not (settled and "lineage_tips_only" in applied)
                and (node.end_reason == END_REASON_COMPRESSION or (node["title"] or "") == CANONICAL_BOT_CHAT_TITLE)):
            continue
        if isinstance(filters.get("archived"), bool) and node.archived != filters["archived"]:
            continue
        if all(fn(node, filters[name]) for name, fn in (trusted_cheap if settled else cheap)):
            found.append(node)
    if refine is not None and found:
        found = refine(found)
    counted = [(name, fn) for name, fn in _COUNTED if filters.get(name) is not None]
    if counted and found:
        facts.load_counts(found)
        found = [n for n in found if all(fn(facts, n, filters[name]) for name, fn in counted)]
    used = [(name, fn) for name, fn in _USED if _applies(filters.get(name), "truthy" if name == "provider" else "notnone")]
    if used and found:
        facts.load_usage(found)
        found = [n for n in found if all(fn(facts, n, filters[name]) for name, fn in used)]
    if filters.get("chat_type") and found:
        facts.load_rows(found)
        found = [n for n in found if facts.chat_type.get(n.id) == filters["chat_type"]]
    if whole_lineages and found:
        assert isinstance(graph, Graph), "a whole-lineage selection walks the full graph"
        chosen = {n.id for n in found}
        ancestors: set[str] = set()
        for node in graph.values():
            if node.id in chosen:
                continue
            current, seen = node, {node.id}
            while (parent := graph.continued_parent(current)) is not None and parent not in seen:
                ancestors.add(parent)
                seen.add(parent)
                current = graph.get(parent)
        found = [n for n in found if n.id not in ancestors]
    return found


def _closure(conn: Any, ids: Sequence[str]) -> dict[str, Node]:
    """The full nodes of ``ids`` and of every session a compression edge reaches below them
    (``maintenance.lineage_down``): two statements, never the catalog."""
    if not ids:
        return {}
    reached = [r[0] for r in conn.execute(_LINEAGE_DOWN, (json.dumps(list(ids)), END_REASON_COMPRESSION))]
    return nodes(conn, reached)


def _drop_ancestors(graph: Graph, found: list[Node]) -> list[Node]:
    """``found`` without a compression ancestor of any row of ``graph`` it does not hold (``select``'s whole-lineage
    rule). ``graph`` holds the ``_closure`` of ``found``'s compression-ended rows: a row whose climb reaches a row of
    ``found`` sits below it over compression edges (only a compression-ended row is anyone's continued parent), so it is
    in the closure, and a climb leaving the closure reaches no row of ``found``."""
    chosen = {n.id for n in found}
    ancestors: set[str] = set()
    for node in graph.values():
        if node.id in chosen:
            continue
        current, seen = node, {node.id}
        while (parent := graph.continued_parent(current)) is not None and parent not in seen:
            ancestors.add(parent)
            seen.add(parent)
            current = graph.get(parent)
    return [n for n in found if n.id not in ancestors]


def _graph_free(criteria: PruneCriteria, narrow: bool) -> bool:
    """Whether a selection reads ``_matched`` instead of the catalog: ``_narrow`` found no workspace filter, or every
    workspace filter set is a str (``_matched`` applies them to the workspace cells of the rows the other filters
    kept)."""
    set_ = [getattr(criteria, name) for name in _PREFIX_FILTERS if getattr(criteria, name)]
    return narrow or (bool(set_) and all(isinstance(value, str) for value in set_))


def _matched(conn: Any, facts: _Facts, cutoff: Optional[float], source: Optional[str], resolved: PruneCriteria, *,
             whole_lineages: bool, ended: Optional[bool] = True, pinned_only: bool = False,
             workspace: bool = False, full: bool = False) -> tuple[list[Node], Graph]:
    """``select``'s rows over the narrow selection (``criteria`` resolved by ``_narrow``, its workspace filters str),
    as ``_Slim`` nodes. The rows its node filters kept read their workspace cells (``maintenance.workspace_cells``:
    cwd, branch, model) when a workspace filter is set or ``workspace`` asks, and the filters run on them before any
    fact is read. ``whole_lineages`` drops compression ancestors over the ``_closure`` of the matched compression-ended
    rows. The graph returned holds the matched rows and that closure (its full nodes): all a delete's guard and
    whole-conversation rule read. The catalog is never read."""
    prefix = [(name, fn, getattr(resolved, name)) for name, _when, fn in _CHEAP
              if name in _PREFIX_FILTERS and getattr(resolved, name)]
    inner = dataclasses.replace(resolved, **{name: None for name in _PREFIX_FILTERS})

    def refine(found: list[Node]) -> list[Node]:
        if not (prefix or workspace):
            return found
        for sid_, cwd, branch, model in conn.execute(_WORKSPACE, (json.dumps([n.id for n in found]),)):
            found_cells = by_id[sid_].cells
            found_cells["cwd"], found_cells["git_branch"], found_cells["model"] = cwd, branch, model
        return [n for n in found if all(fn(n, value) for _name, fn, value in prefix)]
    selection = _selection(conn, cutoff, source, inner, ended, pinned_only)
    by_id = selection.by_id
    found = select(selection, facts, None, source, inner, ended=ended, pinned_only=pinned_only, refine=refine)
    for n in found:
        n.cells.setdefault("link_from_session", None)        # a matched row below no compression root
        n.cells.setdefault("model", None)
    closure = _closure(conn, [n.id for n in found if n.end_reason == END_REASON_COMPRESSION]) if whole_lineages else {}
    if full and found:                  # a delete reads every cell of the rows it matched: an undecodable one fails it
        closure = {**nodes(conn, [n.id for n in found if n.id not in closure]), **closure}
    graph = Graph.of({**{n.id: n for n in found}, **closure})
    if whole_lineages and found:
        found = _drop_ancestors(graph, found)
    return found, graph


def _count_split(conn: Any, cutoff: Optional[float], source: Optional[str], resolved: PruneCriteria,
                 ended: Optional[bool]) -> Optional[int]:
    """The count of ``select``'s rows through ``maintenance.selection_count`` (SQL counts the clean unpinned rows of
    printable ASCII cells, ``select`` decides the rest), or None when a filter set here is one the statement does not
    carry (a fact, title or workspace filter) or binds differently from ``select``'s compare; the caller then selects
    as before."""
    f = dataclasses.asdict(resolved)
    if (any(f.get(name) is not None for name, _fn in _COUNTED) or f.get("chat_type") or f.get("title_like")
            or any(f.get(name) for name in _PREFIX_FILTERS)
            or any(_applies(f.get(name), "truthy" if name == "provider" else "notnone") for name, _fn in _USED)):
        return None

    def recency_bound(value: Any) -> bool:
        return value is None or (isinstance(value, float) and value == value) or (
            isinstance(value, int) and -(1 << 53) <= value <= (1 << 53))
    if not (recency_bound(f["last_active_before"]) and recency_bound(f["last_active_after"])
            and all(f[name] is None or _bound(f[name]) is not None for name in ("started_before", "started_after"))
            and all(not f[name] or _text(f[name]) is not None for name in ("end_reason", "user_id", "chat_id"))
            and (not source or _text(source) is not None)):
        return None
    ended = None if resolved.include_open else ended
    archived = resolved.archived if isinstance(resolved.archived, bool) else None
    params, _later = _selection_params(cutoff, ended, source, archived, False, resolved)
    before, after = f["last_active_before"], f["last_active_after"]
    rows = conn.execute(_COUNT_SPLIT, (*params, None if before is None else float(before),
                                       None if after is None else float(after), END_REASON_COMPRESSION,
                                       ORPHAN_REAP_END_REASON)).fetchall()
    counted = sum(int(row[-1]) for row in rows if row[0] is None)
    decided = _Selection(conn, cutoff, ended=ended, source=source or None, archived=archived, criteria=resolved,
                         rows=[row for row in rows if row[0] is not None])
    return counted + len(select(decided, _Facts(conn), None, source, resolved, ended=ended))


def _recency_order(found: Iterable[Node]) -> list[Node]:
    """By recency then start, ascending (rows without a recency first, as SQL orders NULL)."""
    return sorted(found, key=lambda n: ((n.last_active() is not None), n.last_active() or 0.0, n.started))


def _keep_whole(graph: Graph, conversations: dict[str, list[str]], ids: list[str]) -> list[str]:
    """``ids`` with every local conversation (``delete_engine.local_conversations``) taken whole or not at all, and
    without a compression parent whose continuation after it stays (repeated until stable)."""
    ids = delete_engine.whole_conversations(None, ids, conversations)
    while True:
        chosen = set(ids)
        kept = [sid for sid in ids if all(child in chosen for child in graph.continuation_kids(sid)
                                          if child in graph and graph.continued_parent(graph.by_id[child]) == sid)]
        if len(kept) == len(ids):
            return kept
        ids = kept


def _sessions_of(graph: Graph, ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(graph.by_id[i]["sid"] for i in ids if i in graph))


class _StateView:
    """A pooled reader read the way a state.db writer reads: the selection helpers pick their state-only statement
    forms (``_session_graph``'s writer catalog and nodes, ``_Facts``' exact counts) by the connection's
    ``file``, so a delete's selection planned on a reader reads the same statements, never the projections.db rollup
    (which may lag ``state.db``), that it would read on the writer."""

    __slots__ = ("_conn",)
    file = "state"

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def execute(self, sql: str, params: Any = ()) -> Any:
        return self._conn.execute(sql, params)

    def executemany(self, sql: str, seq_of_params: Any) -> Any:
        return self._conn.executemany(sql, seq_of_params)


def _ledger_busy(conn: Any, ids: Sequence[str]) -> set[str]:
    """The ids whose ledger holds work (a turn or run not terminal)."""
    return {r[0] for r in conn.execute(_LEDGER_BUSY, (json.dumps(list(ids)),))} if ids else set()


def _unguarded(conn: Any, ids: Sequence[str], now: float) -> list[str]:
    """``ids`` without the rows a live compression lock or turn lease guards, checking (and reclaiming when expired)
    the compression lock first: a live lock stops the check before the turn lease, so an expired turn lease behind it
    stays."""
    if not ids:
        return []
    facts = {sid: (bool(lock), bool(lease)) for sid, lock, lease in conn.execute(_LEASE_FACTS, (json.dumps(list(ids)), now))}
    unlocked = [sid for sid in ids if not facts.get(sid, (False, False))[0]]
    if unlocked:
        conn.execute(_RECLAIM_LEASES, (json.dumps(unlocked), "compaction", now))
    free = [sid for sid in unlocked if not facts.get(sid, (False, False))[1]]
    if free:
        conn.execute(_RECLAIM_LEASES, (json.dumps(free), "turn", now))
    return free


def _reclaim_tombstones(conn: Any, now: float) -> None:
    """Reclaim a sweep's expiring fences and the retired turn and run tombstones past the retry horizon (a user
    delete's fence is the deletion fence itself and never ages out)."""
    cutoff = now - RETRY_HORIZON_S
    conn.execute(_RECLAIM_EXPIRING, (cutoff,))
    conn.execute(_RECLAIM_STEER, (cutoff,))
    conn.execute(_RECLAIM_TURNS, (cutoff,))
    conn.execute(_RECLAIM_RUNS, (cutoff,))


def _inside_tree(worktree_path: str) -> Callable[[Optional[str]], bool]:
    """``inside(path)``: the path is the tree or under it (native path identity, either separator; the tree's own
    spelling and its resolved one)."""
    def key(value: Any) -> str:
        return os.path.normcase(str(value)).replace("\\", "/").rstrip("/")

    roots = {key(Path(worktree_path)), key(Path(worktree_path).resolve())}

    def inside(cwd: Optional[str]) -> bool:
        return bool(cwd) and any(key(cwd) == r or key(cwd).startswith(r + "/") for r in roots)
    return inside


# ------------------------------------------------------------------ the repository

class SQLiteV2SessionMaintenance(SessionPortability):
    """Maintenance verbs on the bound profile's sqlite-v2 store."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def _holder(self) -> Any:
        return self._store.holder()

    def _write(self, fn: Callable[[Any], Any]) -> Any:
        with translated():
            return self._holder().write(fn, patience_s=WRITE_PATIENCE_S)

    def _read_graph(self, fn: Callable[[Any, Graph], Any], *, patience_s: Optional[float] = None) -> Any:
        with translated(), self._holder().read(snapshot=True, patience_s=patience_s) as conn:
            return fn(conn, Graph(conn))

    def _delete_selected(self, choose: Callable[[Any, float], tuple[Graph, list[str]]], media_root: str, *,
                         guard: Optional[Callable[[Any, Graph, list[str], float], list[str]]] = None,
                         reclaim: bool = False) -> tuple[SessionId, ...]:
        """Retire what ``choose(conn, now)`` selects (its graph and the ids it matched; reads only) after ``guard`` (the
        checks and writes that must run inside the write transaction: lease reclaims, live ledger work), whole local
        conversations only.

        The selection reads on a snapshot reader before the write transaction, so the writer lock is never held over a
        store-wide read; it reads through :class:`_StateView`, the writer's own state-only statements. Inside the write
        the reader's commit counter is read again: unchanged, no other connection committed since the snapshot (and
        none can while the writer lock is held), so the selection is the write transaction's own state; changed, the
        selection is read again inside the write transaction. Nothing selected (and no tombstone reclaim owed) opens no
        write transaction on a writable store."""
        holder = self._holder()

        def plan(conn: Any, now: float) -> tuple[Graph, list[str], dict[str, list[str]], bool]:
            graph, found = choose(conn, now)
            conversations = delete_engine.local_conversations(conn) if found else {}
            if guard is None:                         # final now: nothing is left for the write transaction to check
                return graph, _sessions_of(graph, _keep_whole(graph, conversations, found)), {}, True
            return graph, found, conversations, False

        with translated(), holder.read() as rd:
            rd.execute("BEGIN")
            try:
                version = rd.execute(_DATA_VERSION).fetchone()[0]
                now = time.time()
                planned = plan(_StateView(rd), now)
                # The reclaim is owed only when a fence or tombstone is past the horizon at the plan's time.
                owed = reclaim and bool(rd.execute(_RECLAIM_OWED, (now - RETRY_HORIZON_S,)).fetchone()[0])
            finally:
                rd.execute("ROLLBACK")
            if not planned[1] and not owed and not holder.read_only:   # a read-only store still refuses below
                return ()

            def write(conn: Any) -> delete_engine.DeleteTxnResult:
                now = time.time()
                current = planned if rd.execute(_DATA_VERSION).fetchone()[0] == version else plan(conn, now)
                graph, ids, conversations, final = current
                if not final:
                    assert guard is not None and not graph.is_lazy, "a guarded selection holds the full graph"
                    ids = _sessions_of(graph, _keep_whole(graph, conversations, guard(conn, graph, ids, now)))
                result = delete_engine.retire_selected(conn, ids, mode="closure", expiring=True,
                                                       media_root=media_root or None, now=now)
                if reclaim:
                    _reclaim_tombstones(conn, now)
                if result.deleted:
                    conn.after_commit(lambda: delete_engine.post_commit_purge(holder, result))
                return result
            deleted = self._write(write).deleted
        return tuple(SessionId(s) for s in deleted)

    # ── prune and sweeps ──

    def prune_sessions(self, older_than_days: Optional[float] = 90, source: Optional[str] = None, *,
                       criteria: PruneCriteria = PruneCriteria(), exclude_active_write_guards: bool = False,
                       media_root: str) -> PruneResult:
        if criteria.include_open:
            raise ValueError("prune_sessions() never deletes open sessions: include_open is archive-only")
        _cutoffs(older_than_days, criteria)                      # a negative retention refuses before any write

        def choose(conn: Any, now: float) -> tuple[Graph, list[str]]:
            resolved, narrow, cutoff = _narrow(older_than_days, criteria)
            if not _graph_free(resolved, narrow):
                graph = Graph(conn)
                return graph, [n.id for n in select(graph, _Facts(conn), older_than_days, source, criteria,
                                                     whole_lineages=True)]
            # The narrow selection (its state.db form on ``_StateView``) and the closed graph of the rows it kept:
            # their full nodes and every row below them over compression edges, all the guard and the whole-
            # conversation rule read (``whole_conversations`` only drops). Never the catalog.
            found, graph = _matched(conn, _Facts(conn), cutoff, source, resolved, whole_lineages=True, full=True)
            return graph, [n.id for n in found]

        def guard(conn: Any, graph: Graph, found: list[str], now: float) -> list[str]:
            if exclude_active_write_guards:
                free = set(_unguarded(conn, _sessions_of(graph, found), now))
                found = [sid for sid in found if graph.by_id[sid]["sid"] in free]
            busy = _ledger_busy(conn, _sessions_of(graph, found))
            return [sid for sid in found if graph.by_id[sid]["sid"] not in busy]
        deleted = self._delete_selected(choose, media_root, guard=guard, reclaim=True)
        return PruneResult(count=len(deleted), deleted_ids=deleted)

    def prune_empty_ghost_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        def choose(conn: Any, now: float) -> tuple[Graph, list[str]]:
            cutoff = now - GHOST_SESSION_MIN_AGE.total_seconds()
            found = [r[0] for r in conn.execute(_GHOSTS, (GHOST_SESSION_SOURCE, cutoff)).fetchall()]
            if found:
                # A pin keeps its own row and the continuations of its pinned segment (main 393773ea0e6), read as
                # ``sweep_orphaned_sessions`` reads them: the pinned rows, then the closure below the compressed ones.
                pinned = conn.execute(_PINNED_ROWS, (END_REASON_COMPRESSION,)).fetchall()
                kept = {r[0] for r in pinned}
                if chained := [sid for sid, ends_compressed in pinned if ends_compressed]:
                    kept |= _chains(Graph.of(_closure(conn, chained)), chained)
                found = [sid for sid in found if sid not in kept]
            graph = Graph.lazy(conn)                 # the ghosts' own nodes and children only, never the catalog
            graph.prefetch(found)
            return graph, found
        return self._delete_selected(choose, media_root)

    def prune_stale_open_empty_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        holder = self._holder()

        def write(conn: Any) -> delete_engine.DeleteTxnResult:
            result = delete_engine.execute_delete_in_txn(conn, (), mode="stale_open", media_root=media_root,
                                                         now=time.time())
            if result.deleted:
                conn.after_commit(lambda: delete_engine.post_commit_purge(holder, result))
            return result
        return tuple(SessionId(s) for s in self._write(write).deleted)

    def sweep_orphaned_sessions(self, *, max_idle_seconds: float, sources: tuple[str, ...] = ("tui", "desktop", "subagent"),
                                exclude_ids: tuple[str, ...] = (), exclude_pinned: bool = False,
                                heartbeat_staleness_seconds: Optional[float] = None,
                                heartbeat_ownership_grace_seconds: Optional[float] = None,
                                respect_gateway_heartbeats: bool = True) -> tuple[SessionId, ...]:
        srcs = tuple(s for s in sources if s)
        if max_idle_seconds <= 0 or not srcs:
            return ()
        staleness = heartbeat_staleness_seconds if heartbeat_staleness_seconds and heartbeat_staleness_seconds > 0 \
            else max_idle_seconds * 2
        grace = heartbeat_ownership_grace_seconds if heartbeat_ownership_grace_seconds is not None \
            and heartbeat_ownership_grace_seconds >= 0 else staleness
        excluded = {str(x) for x in exclude_ids if x}

        def write(conn: Any) -> list[str]:
            now = time.time()
            cutoff = now - max_idle_seconds
            ids = [r[0] for r in conn.execute(_OPEN_OF_SOURCES, (json.dumps(list(srcs)), cutoff)).fetchall()]
            found = nodes(conn, ids)
            kept: set[str] = set()
            if exclude_pinned and found:
                # A pin keeps its own row and, when the row ends by compression, its chain: read through the closed
                # graph of the rows below it (``_closure``), never the whole catalog. Every session's cells are
                # still read once, so a cell that is not valid UTF-8 fails the sweep.
                pinned = conn.execute(_PINNED_ROWS, (END_REASON_COMPRESSION,)).fetchall()
                conn.execute(_SESSION_CELLS).fetchall()
                kept = {r[0] for r in pinned}
                if chained := [sid for sid, ends_compressed in pinned if ends_compressed]:
                    kept |= _chains(Graph.of(_closure(conn, chained)), chained)   # two statements, any chain length
            victims = [sid for sid in ids if sid in found and sid not in excluded and sid not in kept
                       and _before(found[sid].last_active(), cutoff)]
            victims = _unguarded(conn, victims, now)
            if victims and respect_gateway_heartbeats:
                owned = {r[0] for r in conn.execute(_HEARTBEAT_OWNS, (json.dumps(victims), now - staleness, grace))}
                victims = [sid for sid in victims if sid not in owned]
            if victims:
                conn.execute(_END_ORPHANS, (json.dumps(victims), now, ORPHAN_REAP_END_REASON))
                bump_session_projection_revision(conn)
            return victims
        return tuple(SessionId(s) for s in self._write(write))

    def compact_settled_results(self) -> int:
        def plan(conn: Any, now: float) -> tuple[dict[str, Any], list[tuple[str, float]], list[str]]:
            state = _load_marks(conn)
            seen = set(state["marks"]) | set(state["edge"])
            fresh = [(str(t), float(s)) for t, s in conn.execute(_SETTLED, (state["through"], STEERING)).fetchall()
                     if str(t) not in seen]
            horizon = now - RETRY_HORIZON_S
            due = sorted((at, tid) for tid, at in state["marks"].items() if at <= horizon)
            return state, fresh, [t for _a, t in due]

        with translated(), self._holder().read() as conn:
            # The probe answers the common call (nothing fresh, nothing due) without ``_load_marks``.
            if not _compaction_owed(conn, time.time()):
                return 0
            _state, fresh, due = plan(conn, time.time())
        if not fresh and not due:
            return 0

        def write(conn: Any) -> int:
            now = time.time()
            state, fresh, due = plan(conn, now)
            before = json.dumps(state, sort_keys=True)
            for tid, settled in fresh:
                state["marks"].setdefault(tid, now)
                if settled > state["through"]:
                    state["through"], state["edge"] = settled, []
                if settled == state["through"]:
                    state["edge"].append(tid)
            # The batch: at most MAX_ROWS due marks, and only as many bodies as the character budget allows (sizes are
            # read first, so no body past the budget is loaded).
            batch = due[:_COMPACT_MAX_ROWS]
            sizes = dict(conn.execute(_RESULT_SIZES, (json.dumps(batch), STEERING)).fetchall()) if batch else {}
            taken: list[str] = []
            spent = 0
            for tid in batch:
                if taken and spent >= _COMPACT_MAX_CHARS:
                    break
                state["marks"].pop(tid, None)
                if sizes.get(tid):
                    taken.append(tid)
                    spent += int(sizes[tid])
            stored = dict(conn.execute(_RESULTS, (json.dumps(taken), STEERING)).fetchall()) if taken else {}
            updates = [(tid, new) for tid in taken if (new := delete_engine.compact_result(stored.get(tid))) not in
                       (None, stored.get(tid))]
            compacted = len(updates)
            if updates:
                conn.executemany(_COMPACT, updates)
            if json.dumps(state, sort_keys=True) != before:
                conn.execute(_MARKS_SET, (_MARKS_KEY, json.dumps(state, sort_keys=True)))
            return compacted
        return self._write(write)

    def auto_archive_lineage(self, session_id: SessionId) -> bool:
        def write(conn: Any) -> bool:
            if not read_rows(conn, [str(session_id)]):
                return False
            ids = compression_component(conn, str(session_id))
            found = nodes(conn, ids)
            sessions = list(dict.fromkeys(found[i]["sid"] for i in ids if i in found))
            conn.execute(_ARCHIVE_AUTO, (json.dumps(sessions), time.time()))
            bump_session_projection_revision(conn)
            return True
        return bool(self._write(write))

    # ── selection reads and the idle archive ──

    def list_prune_candidates(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                              criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = False,
                              ) -> tuple[PruneCandidate, ...]:
        def candidates(facts: _Facts, found: Iterable[Node]) -> tuple[PruneCandidate, ...]:
            # Each row's recency and start read once, in match order (``_Slim``'s rules on the full node's cells: the
            # values and warnings of ``Node.last_active`` and ``Node.started``), then the recency order over them.
            keyed = []
            for n in found:
                slim = n if isinstance(n, _Slim) else _Slim(n.cells)
                keyed.append((n, slim.last_active(), slim.started))
            keyed.sort(key=lambda k: (k[1] is not None, k[1] or 0.0, k[2]))
            facts.load_counts([n for n, _at, _start in keyed])
            return tuple(PruneCandidate(
                session_id=SessionId(n.id), source=n.source, title=n["title"], model=n["model"], started_at=start,
                last_active=at, ended_at=n.ended_at, message_count=facts.message_count(n),
                archived=int(n.archived)) for n, at, start in keyed)

        resolved, narrow, cutoff = _narrow(older_than_days, criteria)
        if _graph_free(resolved, narrow):
            # The narrow selection matches; only the rows it kept read their full node (workspace, title, model) and,
            # for whole lineages, the rows below them: never the catalog.
            with translated(), self._holder().read(snapshot=True) as conn:
                facts = _Facts(conn)
                matched, _graph = _matched(conn, facts, cutoff, source, resolved, whole_lineages=whole_lineages,
                                           workspace=True)
                return candidates(facts, matched)

        def read(conn: Any, graph: Graph) -> tuple[PruneCandidate, ...]:
            facts = _Facts(conn)
            return candidates(facts, select(graph, facts, older_than_days, source, criteria,
                                            whole_lineages=whole_lineages))
        return self._read_graph(read)

    def _count(self, older_than_days: Optional[float], source: Optional[str], criteria: PruneCriteria,
               **how: Any) -> int:
        """The number of rows ``select`` matches: counted in SQL where every filter set is one the count statement
        carries (``_count_split``), else read through ``_Selection`` (the pinned rows alone for a pinned-only count),
        and through ``_matched`` (the kept rows' full nodes, never the catalog) when a workspace filter is set."""
        resolved, narrow, cutoff = _narrow(older_than_days, criteria)
        if not _graph_free(resolved, narrow):
            return self._read_graph(lambda conn, graph: len(select(graph, _Facts(conn), None, source, resolved, **how)))
        ended = how.get("ended", True)
        with translated(), self._holder().read(snapshot=True) as conn:
            if not narrow:
                return len(_matched(conn, _Facts(conn), cutoff, source, resolved, whole_lineages=False, ended=ended,
                                    pinned_only=bool(how.get("pinned_only")))[0])
            if not how.get("pinned_only") and (counted := _count_split(conn, cutoff, source, resolved, ended)) is not None:
                return counted
            found = select(_selection(conn, cutoff, source, resolved, ended, bool(how.get("pinned_only"))),
                           _Facts(conn), None, source, resolved, **how)
        return len(found)

    def count_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                            criteria: PruneCriteria = PruneCriteria(), pinned_only: bool = False) -> int:
        return self._count(older_than_days, source, criteria, pinned_only=pinned_only)

    def count_open_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                                 criteria: PruneCriteria = PruneCriteria()) -> int:
        if criteria.include_open:
            return 0
        return self._count(older_than_days, source, criteria, ended=False)

    def prune_reclaim_estimate(self, older_than_days: Optional[float], source: Optional[str] = None, *,
                               criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = True,
                               measure_total_bytes: bool = True) -> PruneReclaimEstimate:
        def read(conn: Any, graph: Graph) -> PruneReclaimEstimate:
            found = select(graph, _Facts(conn), older_than_days, source, criteria, whole_lineages=whole_lineages)
            total = len(graph.by_id)
            if not found:
                return PruneReclaimEstimate(prunable=0, total=total, prunable_bytes=0, total_bytes=None)
            prunable_bytes = conn.execute(_STORED_BYTES, (json.dumps(_sessions_of(graph, (n.id for n in found))),)
                                          ).fetchone()[0]
            total_bytes = conn.execute(_ALL_BYTES).fetchone()[0] if measure_total_bytes else None
            return PruneReclaimEstimate(prunable=len(found), total=total, prunable_bytes=int(prunable_bytes),
                                        total_bytes=None if total_bytes is None else int(total_bytes))
        return self._read_graph(read)

    def list_idle_archive_candidates(self, idle_days: float, *, exclude_pinned: bool = True) -> tuple[SessionId, ...]:
        if idle_days is None or idle_days < 0:
            return ()
        cutoff = time.time() - float(idle_days) * 86400.0
        with translated(), self._holder().read(snapshot=True) as conn:
            rows = conn.execute(_IDLE_ROWS, (cutoff, END_REASON_COMPRESSION, CANONICAL_BOT_CHAT_TITLE)).fetchall()
            kept: set[str] = set()
            if exclude_pinned:
                # A pinned row not ended by compression keeps only itself; the others keep their chains.
                kept = {r[0] for r in rows if r[2] is not None}
                if chained := [r[0] for r in rows if r[2]]:
                    kept |= _chains(Graph.lazy(conn), chained)
        found = []
        for sid, started, _pin, considered, last_active, corrupt_activity, due in rows:
            if not considered or sid in kept:
                continue
            if corrupt_activity is not None:
                stored_instant(corrupt_activity, session_id=sid, field="last_active")    # its warning, as Node's
            if last_active is None:
                _epoch(started, sid, "started_at")                                      # untrusted: its warning
            elif due:                                                                   # the statement's compare
                _epoch(started, sid, "started_at")                                      # an untrusted start warns
                found.append(sid)
        # The statement's order: by start, a start outside the trust window as 0 (``_Slim.started``).
        return tuple(SessionId(sid) for sid in found)

    # ── backend heartbeats ──

    def register_backend_heartbeat(self, *, backend_id: str, pid: int, started_at: float,
                                   last_heartbeat: Optional[float] = None, profile: str = "", host: str = "") -> None:
        if not backend_id:
            return
        at = time.time() if last_heartbeat is None else float(last_heartbeat)
        self._write(lambda conn: conn.execute(_HEARTBEAT, (str(backend_id), str(profile), int(pid), str(host),
                                                           float(started_at), at)))

    def clear_backend_heartbeat(self, backend_id: str) -> bool:
        if not backend_id:
            return False
        return bool(self._write(lambda conn: conn.execute(_CLEAR_HEARTBEAT, (str(backend_id),)).rowcount > 0))

    # ── read-only probes ──

    def assert_export_safe(self, session_id: SessionId, max_messages: int) -> int:
        if max_messages < 0:
            raise ValueError("max_messages must be non-negative")
        if max_messages == 0:
            return 0
        with translated(), self._holder().read() as conn:
            count = int(conn.execute(_EXPORT_COUNT, (str(session_id), 1, 1 << 62, max_messages + 1)).fetchone()[0])
        if count > max_messages:
            raise ExportTooLarge(session_id, count, max_messages)
        return count

    def session_projection_revision(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[int, int]]:
        with translated():
            return projections_maint.session_projection_revision(self._holder(), busy_timeout_s=busy_timeout_s)

    def session_projection_digest(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[tuple[str, ...], bytes]]:
        with translated():
            return projections_maint.session_projection_digest(self._holder(), busy_timeout_s=busy_timeout_s)

    def session_change_window(self, *, max_rows: int, named_ids: Collection[str] = (),
                              since_revision: Optional[int] = None, max_outside: int,
                              busy_timeout_s: float = 0.05) -> Optional[SessionChangeWindow]:
        with translated():
            return projections_maint.session_change_window(self._holder(), max_rows=max_rows, named_ids=named_ids,
                                                           max_outside=max_outside, busy_timeout_s=busy_timeout_s)

    def _tree_rows(self, worktree_path: str, fn: Callable[[Any, list[tuple[str, Any, Any]]], Any]) -> Any:
        """``fn(conn, rows)`` over the (id, ended_at, chat_id) of every session whose workspace is the tree or under it."""
        inside = _inside_tree(worktree_path)
        with translated(), self._holder().read(snapshot=True, patience_s=_WORKTREE_READ_BUSY_S) as conn:
            return fn(conn, [(r[_ID], r[_ENDED], r[_CHAT]) for r in conn.execute(_SESSION_CELLS) if inside(r[_CWD])])

    def retained_tree_is_live(self, worktree_path: str, *, pending_only: bool = False) -> bool:
        def read(conn: Any, found: list[tuple[str, Any, Any]]) -> bool:
            ids = [sid for sid, _ended, _chat in found]
            return bool(ids) and conn.execute(_TREE_LIVE, (json.dumps(ids), int(pending_only))).fetchone() is not None
        return self._tree_rows(worktree_path, read)

    def tree_served_sessions(self, worktree_path: str) -> TreeServeFacts:
        def read(conn: Any, found: list[tuple[str, Any, Any]]) -> TreeServeFacts:
            if any(ended is None for _sid, ended, _chat in found):
                return TreeServeFacts(served=True)
            if found and conn.execute(_TREE_AUTOMATIONS, (json.dumps([sid for sid, _e, _c in found]),)).fetchone():
                return TreeServeFacts(served=True)
            return TreeServeFacts(served=False, chat_ids=frozenset(chat for _sid, _ended, chat in found if chat))
        return self._tree_rows(worktree_path, read)


def _compaction_owed(conn: Any, now: float) -> bool:
    """Whether ``compact_settled_results``' plan can find work: False only when the stored marks are in the layout
    ``_load_marks`` keeps (a numeric watermark, marks that are all int or float, an edge list) and hold no mark due by
    the horizon and no settled turn at or past the watermark that no mark or edge entry names. It reads what the plan
    reads (the marks row, then ``maintenance.settled``) but checks the marks at C speed (``map``, ``set``, ``min``)
    instead of validating and copying each one; any other layout reads as possible work, so the plan decides."""
    row = conn.execute(_MARKS, (_MARKS_KEY,)).fetchone()
    try:
        state = json.loads(row[0]) if row else None
    except ValueError:
        return True
    if not isinstance(state, dict):
        return True
    through, marks, edge = state.get("through"), state.get("marks"), state.get("edge", [])
    if type(through) not in (int, float) or not isinstance(marks, dict) or not isinstance(edge, list):
        return True
    if not set(map(type, marks.values())) <= {int, float}:
        return True
    values = marks.values()
    if marks and (min(values) <= now - RETRY_HORIZON_S or any(map(math.isnan, values))):   # NaN hides from min
        return True
    seen = set(map(str, edge))
    return any(str(t) not in marks and str(t) not in seen
               for t, _s in conn.execute(_SETTLED, (float(through), STEERING)).fetchall())


def _load_marks(conn: Any) -> dict[str, Any]:
    """The compaction marks (a fresh state when unset or not this layout: legacy integer-seq marks are ignored)."""
    row = conn.execute(_MARKS, (_MARKS_KEY,)).fetchone()
    try:
        state = json.loads(row[0]) if row else None
        if (isinstance(state, dict) and isinstance(state.get("through"), (int, float))
                and isinstance(state.get("marks"), dict) and isinstance(state.get("edge", []), list)
                and all(isinstance(k, str) and isinstance(v, (int, float)) for k, v in state["marks"].items())):
            return {"through": float(state["through"]), "edge": [str(t) for t in state.get("edge", [])],
                    "marks": {k: float(v) for k, v in state["marks"].items()}}
    except ValueError:
        pass
    return {"through": 0.0, "edge": [], "marks": {}}


register_repository("maintenance", SQLiteV2SessionMaintenance)
