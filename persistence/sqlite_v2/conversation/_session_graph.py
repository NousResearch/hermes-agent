"""The session graph on the sqlite-v2 schema: narrow per-id facts (``Node``) and the lineage rules over them.

A node is one session with the facts every listing filter and lineage walk reads:
start, title, effective end, parent edge, source and routing, config markers, workspace, view flags, activity and the
newest stored message time (the rollup row plus the message tail past its watermark). The same projection is read for
every id of the store (``sessions.catalog``: the listings, counts and sweeps), for a JSON array of ids
(``sessions.nodes``) and for the children of one id (``sessions.children``: the forward lineage walks), so a walk reads
one statement per hop and a listing reads the store once, never one statement per session.

The edges, evaluated when read as the contract defines them: a child *continues* its parent over a compression edge
when the parent ended by compression and the child carries no branch, delegate or reset marker naming it and is no
``tool`` row.

The node row keeps the cells a folded segment once filled (``seg``, ``first_seq``, ``next_start``, ``next_seq``,
``prev_segment``, ``link_from_segment``) as constants (NULL, 1, NULL, NULL, NULL, NULL), so every reader of a node keeps
its shape; the statements no longer read ``session_aliases`` or a segment column.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Sequence

from persistence.conversation.messages import CONTENT_REFUSED_DISPLAY_KIND
from persistence.conversation.sessions import END_REASON_COMPRESSION, parse_model_config
from persistence.core.conventions import stored_instant

from .. import sql_registry

if TYPE_CHECKING:
    from ._session_rows import Row

__all__ = [
    "RESET_REASONS", "Graph", "Node", "activity_nodes", "bounded_nodes", "children_of", "delegate_children",
    "descendant_nodes", "nodes", "nodes_since", "recency_key",
]

RESET_REASONS = ("session_reset", "session_switch", "idle", "daily", "suspended", "resume_pending_expired")
_FORK_KEYS = ("_branched_from", "_delegate_from", "_reset_from")
_EPOCH_MAX = 4200000000
_UNREAD = object()
_MSG = "('message','observation','compaction')"

# The upper bound of the seq range a node reads: the open end the segment ranges used, kept so every range reads
# exactly the rows it read before (seq has no upper CHECK).
_SEQ_END = 4611686018427387904


def newest_prefix(sid: str, m: str = "m") -> str:
    """The prefix hash of session ``sid``'s newest prefix entry: a seek of messages_edits (session_id, kind) read
    backwards by seq (the ``kind != 'message'`` term is the partial index's own predicate)."""
    return f"""(SELECT {m}.prefix_sha256 FROM messages {m} INDEXED BY messages_edits
        WHERE {m}.session_id = {sid} AND {m}.kind != 'message' AND {m}.kind = 'prefix'
        ORDER BY {m}.seq DESC LIMIT 1)"""


def voice_chat_sql(sid: str) -> str:
    """Session ``sid`` is a voice-only chat (``_voice_chat`` true in its newest prefix's config, legacy's
    ``json_extract(...) IS 1``): a chat the user had though it holds no message, so it clears the one-message floor.
    The config is read off the narrow covering index, never the prompt-bearing row."""
    return f"""((SELECT CASE WHEN json_valid(vx.model_config_json) THEN json_extract(vx.model_config_json, '$._voice_chat') END
        FROM prefixes vx INDEXED BY p1_prefixes_narrow WHERE vx.sha256 = {newest_prefix(sid, 'vm')}) IS 1)"""


def _shown_only_sql(sid: str) -> str:
    """Session ``sid`` keeps a message on display that the model no longer reads (refused, or stopped before its turn
    began): an archived row, not taken back, whose display kind, as its newest display edit left it, says so. Read off
    the session's covers, so a session no cover archived anything of costs one seek."""
    return f"""EXISTS (SELECT 1 FROM messages kc INDEXED BY messages_edits CROSS JOIN messages km
        ON km.session_id = kc.session_id AND km.seq BETWEEN kc.from_seq AND kc.to_seq
        WHERE kc.session_id = {sid} AND kc.kind != 'message' AND kc.kind IN ('compaction','prune') AND km.kind IN {_MSG}
          AND COALESCE(
              (SELECT kp.body FROM messages ke INDEXED BY messages_edit_target
               CROSS JOIN parts kp ON kp.message_id = ke.id AND kp.ordinal = 8
               WHERE ke.session_id = km.session_id AND ke.kind = 'edit' AND ke.to_seq = km.seq
                 AND ke.edit_op IN ('content','api_content','display','prune_rewrite') ORDER BY ke.seq DESC LIMIT 1),
              (SELECT kp.body FROM parts kp WHERE kp.message_id = km.id AND kp.ordinal = 8))
              = '{CONTENT_REFUSED_DISPLAY_KIND}'
          AND NOT EXISTS (SELECT 1 FROM messages kr INDEXED BY messages_edits
                          WHERE kr.session_id = km.session_id AND kr.kind != 'message' AND kr.kind = 'rewind'
                            AND kr.seq > km.seq AND km.seq BETWEEN kr.from_seq AND kr.to_seq)
          AND NOT EXISTS (SELECT 1 FROM messages kd INDEXED BY messages_edit_target
                          WHERE kd.session_id = km.session_id AND kd.kind = 'edit' AND kd.to_seq = km.seq
                            AND kd.edit_op = 'deactivate'))"""


_NODE_SELECT = """
    g.id, g.id, NULL, 1, s.created_at, s.title, s.title_source, s.ended_at, s.end_reason, NULL, NULL, NULL,
    k.kind, k.from_session_id, NULL,
    o.source, o.created_source, o.user_id, o.session_key, o.chat_id, o.profile_name,
    x.model_config_json, x.cwd, x.git_repo_root, x.git_branch, x.system_prompt_sha256 IS NOT NULL, x.model,
    v.pinned, v.archived, v.hidden, v.last_read_at, r.activity_at, s.created_via"""

_NODE_JOINS = f"""
    CROSS JOIN sessions s ON s.id = g.id
    LEFT JOIN session_origins o ON o.session_id = g.id
    LEFT JOIN session_runtime r ON r.session_id = g.id
    LEFT JOIN session_views v ON v.session_id = g.id AND v.principal_id = s.owner_principal_id
    LEFT JOIN links k ON k.session_id = g.id
    LEFT JOIN prefixes x ON x.sha256 = {newest_prefix('g.id')}"""

# The newest stored message time of one node: its rollup row and the tail past the row's head (the whole log while no
# fold ran), one (session_id, seq) range.
_NEWEST = f"""
    (SELECT MAX(t.created_at) FROM messages t
     WHERE t.session_id = q.sid AND t.seq > COALESCE(ru.head_seq, 0) AND t.seq < {_SEQ_END}
       AND t.kind IN {_MSG} AND t.created_at BETWEEN 0 AND {_EPOCH_MAX}),
    CASE WHEN ru.last_msg_at BETWEEN 0 AND {_EPOCH_MAX} THEN ru.last_msg_at END"""

# The resume descent's probe: whether the node holds at least ?2 message entries, live or not (a walk of ?2 entries).
_HAS_MIN = f"""
    CASE WHEN ?2 > 0 THEN (SELECT 1 FROM messages c WHERE c.session_id = q.sid AND c.seq < {_SEQ_END}
        AND c.kind IN {_MSG} ORDER BY c.seq LIMIT 1 OFFSET MAX(?2 - 1, 0)) IS NOT NULL ELSE 1 END"""

# The ``min_message_count`` probe of every other node read: whether at least ?2 of them are live (no later compaction,
# prune or rewind covers them), newest first: a chat whose messages were all undone is below a minimum of one. 1 when
# they are, else 0; 2 for a chat below a minimum of one that still shows a message kept from the model
# (``_shown_only_sql``), which a listing's floor lets through as it does a voice-only chat (main e83155cc7d8).
_HAS_LIVE = f"""
    CASE WHEN ?2 <= 0 THEN 1 WHEN (SELECT 1 FROM messages c WHERE c.session_id = q.sid AND c.seq < {_SEQ_END}
        AND c.kind IN {_MSG} AND NOT EXISTS (
            SELECT 1 FROM messages v INDEXED BY messages_edits_seq
            WHERE v.session_id = q.sid AND v.kind != 'message' AND v.kind IN ('compaction','prune','rewind')
              AND v.seq > c.seq AND c.seq BETWEEN v.from_seq AND v.to_seq)
        ORDER BY c.seq DESC LIMIT 1 OFFSET MAX(?2 - 1, 0)) IS NOT NULL THEN 1
        WHEN ?2 = 1 AND {_shown_only_sql('q.sid')} THEN 2 ELSE 0 END"""


def _node_statement(name: str, targets: str, *, reason: str, expect: str, rollup: bool = True,
                    walk_key: str = "NULL", source: str = "g") -> str:
    """A node read over the ids of ``source`` (a CTE of ``targets`` named g by default, else a table aliased g);
    ``rollup`` False is the writer connection's form (state.db only: the whole message range); ``walk_key`` is the
    order a bounded walk read the node in (NULL for reads that are no walk)."""
    joined = ("LEFT JOIN pj.session_rollup ru ON ru.session_id = q.sid"
              if rollup else "LEFT JOIN (SELECT NULL AS head_seq, NULL AS last_msg_at) ru ON 0")
    ctes = f"{targets},\n        " if targets else ""
    return sql_registry.declare(
        name, "user read",
        f"""WITH {ctes}q({', '.join(NODE_COLUMNS[:-4])}) AS MATERIALIZED (SELECT {_NODE_SELECT} FROM {source} {_NODE_JOINS})
        SELECT q.*, {_NEWEST}, {_HAS_LIVE}, {walk_key}
        FROM q {joined}""",
        reason=reason, expect=expect,
    )


# Every session, read in key order: the primary-key walk the catalog always read (a CTE of sessions alone is flattened,
# and SQLite then walks a narrower covering index in another order; NOT INDEXED does not stop that on a WITHOUT ROWID
# table, so the walk names the primary key's own index).
_ALL = "sessions g INDEXED BY sqlite_autoindex_sessions_1"
_G_FROM_T = """g(id) AS (SELECT s.id FROM t CROSS JOIN sessions s ON s.id = t.id)"""
_G_IDS = "t(id) AS (SELECT DISTINCT value FROM json_each(?1)),\n    " + _G_FROM_T
def _view_ok(sid: str) -> str:
    """The view filters of a bounded walk over session ``sid`` (the owner's view row; archive state is
    lineage-wide): ?3 = 0 admits every session, 1 only unarchived ones, 2 only archived ones; ?5 = 0 leaves hidden
    sessions out."""
    return f"""(?3 = 0 OR (?3 = 2) = EXISTS (
        SELECT 1 FROM sessions a CROSS JOIN session_views av ON av.session_id = a.id AND av.principal_id = a.owner_principal_id
        WHERE a.id = {sid} AND av.archived IS NOT NULL))
      AND (?5 OR NOT EXISTS (
        SELECT 1 FROM sessions h CROSS JOIN session_views hv ON hv.session_id = h.id AND hv.principal_id = h.owner_principal_id
        WHERE h.id = {sid} AND hv.hidden = 1))"""


# The ?1 most recently active candidates (the design's sidebar read): the rollup's recency walk, plus every session the
# tail past the fold watermarks touched (new messages, activity stamps, new sessions), each at the newer of its tail
# and rollup recency, in the order (key descending, id ascending: the rollup index's own order). Before any fold the
# tail is the whole store. ?8 and ?9, when set, are the key and id of the last candidate an earlier batch of the walk
# read: only candidates after it in that order are read, so a later batch reads on instead of from the top again. The
# rollup walk skips a row the tail lifts to or above that point, so its LIMIT counts only rows the batch can return
# (a short batch is the end of the store).
_G_RECENT = f"""rs(m, r, f) AS (SELECT COALESCE(MAX(msg_through), 0), COALESCE(MAX(runtime_through), 0),
                              COALESCE(MAX(folded_at), 0) FROM pj.rollup_state),
    tail(sid, at) AS MATERIALIZED (
        SELECT session_id, MAX(created_at) FROM messages NOT INDEXED
        WHERE id > (SELECT m FROM rs) AND kind IN {_MSG} GROUP BY session_id
        UNION ALL
        SELECT session_id, activity_at FROM session_runtime INDEXED BY session_runtime_activity
        WHERE activity_at > (SELECT r FROM rs)
        UNION ALL
        SELECT id, created_at FROM sessions INDEXED BY sessions_created WHERE created_at > (SELECT f FROM rs)),
    top(sid, at) AS (SELECT r.session_id, r.last_activity_at FROM pj.session_rollup r INDEXED BY session_rollup_recent
                     WHERE (?7 <= 0 OR r.live_count >= ?7 OR (?7 <= 1 AND ({voice_chat_sql('r.session_id')}
                                OR (r.live_count = 0 AND {_shown_only_sql('r.session_id')}))))
                       AND (?8 IS NULL OR ((r.last_activity_at < ?8 OR (r.last_activity_at = ?8 AND r.session_id > ?9))
                            AND NOT EXISTS (SELECT 1 FROM tail tt WHERE tt.sid = r.session_id
                                            AND (tt.at > ?8 OR (tt.at = ?8 AND tt.sid <= ?9)))))
                       AND (?6 = 0 OR NOT EXISTS (SELECT 1 FROM links dk WHERE dk.session_id = r.session_id
                                                  AND dk.kind = 'delegation'))
                       AND {_view_ok('r.session_id')}
                     ORDER BY r.last_activity_at DESC, r.session_id ASC LIMIT ?1 + 0),
    keyed(sid, at) AS (
        SELECT c.sid, MAX(MAX(c.at), COALESCE((SELECT ru.last_activity_at FROM pj.session_rollup ru
                                                WHERE ru.session_id = c.sid), 0))
        FROM (SELECT sid, at FROM tail UNION ALL SELECT sid, at FROM top) c WHERE {_view_ok('c.sid')}
        GROUP BY c.sid),
    cand(sid, at) AS (SELECT sid, at FROM keyed WHERE ?8 IS NULL OR at < ?8 OR (at = ?8 AND sid > ?9)
                      ORDER BY at DESC, sid ASC LIMIT ?1 + 0),
    t(id) AS (SELECT sid FROM cand),
    """ + _G_FROM_T


def is_voice_chat(node: Node | Row) -> bool:
    """``voice_chat_sql`` on a node's or row's config: ``_voice_chat`` is JSON true or the number 1."""
    value = node.config.get("_voice_chat")
    return value is True or (isinstance(value, (int, float)) and not isinstance(value, bool) and value == 1)


def _trusted_start(column: str) -> str:
    """A trusted start as a sort key: the start inside the trust window, else 0 (``Node.started``)."""
    return f"CASE WHEN {column} BETWEEN 0 AND {_EPOCH_MAX} THEN {column} ELSE 0.0 END"


def _source_ok(sid: str) -> str:
    """Session ``sid``'s source (``Node.source``: its origin's, else empty) is none of the JSON array ?6."""
    return f"""COALESCE((SELECT so.source FROM session_origins so WHERE so.session_id = {sid}), '') COLLATE BINARY
          NOT IN (SELECT value FROM json_each(?6))"""


_NO_ACTIVITY = "NOT EXISTS (SELECT 1 FROM session_runtime r WHERE r.session_id = {} AND r.activity_at IS NOT NULL)"


def _not_delegate(sid: str) -> str:
    """With ?4, session ``sid`` carries no ``_delegate_from`` marker in its config (``Node.config``: its newest prefix
    row). Only a marker the decode would surely read drops a node: an object whose last ``_delegate_from`` member is
    not null, in text holding no NUL (SQLite's JSON reader stops at one, Python's refuses what follows it); any other
    config is left to the caller. The config is read off the narrow covering index, never the prompt-bearing row."""
    return f"""(?4 = 0 OR NOT EXISTS (
        SELECT 1 FROM prefixes dx INDEXED BY p1_prefixes_narrow WHERE dx.sha256 = {newest_prefix(sid, 'dm')}
          AND instr(CAST(dx.model_config_json AS BLOB), x'00') = 0
          AND json_valid(dx.model_config_json) AND json_type(dx.model_config_json) = 'object'
          AND (SELECT de.type FROM json_each(dx.model_config_json) de WHERE de.key = '_delegate_from'
               ORDER BY de.id DESC LIMIT 1) <> 'null'))"""


# The ?1 sessions with the highest activity-or-start key: the activity stamp, else the trusted start
# (``Node.activity_or_start``), among those the view filters (?3, ?5) and, with ?4, the delegate filter admit. The
# sessions split into disjoint parts, each walked in its own key order and cut to ?1: stamped sessions by
# session_runtime_activity (``wa``); unstamped sessions by sessions_created over the trust window, and the untrusted
# starts that key at 0. Once ``wa`` holds ?1 rows, its ?1-th key (``fl``) bounds the other parts from below (a row keyed
# under it cannot make the cut), so the unstamped walks stop there. The merge cut to ?1 is the exact top ?1 of the
# whole store. ?6 is the JSON array of sources the browse excludes, dropped in the walk itself (a store holding many
# excluded sessions, newer than the ones the browse lists, no longer grows the walk batch after batch).
_G_ACTIVITY = f"""wa(id, at) AS MATERIALIZED (
        SELECT r.session_id, r.activity_at FROM session_runtime r INDEXED BY session_runtime_activity
        CROSS JOIN sessions s ON s.id = r.session_id
        WHERE r.activity_at IS NOT NULL AND {_view_ok('s.id')} AND {_not_delegate('s.id')} AND {_source_ok('s.id')}
        ORDER BY r.activity_at DESC LIMIT ?1 + 0),
    fl(at) AS (SELECT COALESCE((SELECT at FROM wa ORDER BY at DESC LIMIT 1 OFFSET ?1 - 1), 0.0)),
    w(id, at) AS (
        SELECT id, at FROM wa
        UNION ALL
        SELECT * FROM (SELECT s.id, s.created_at FROM sessions s INDEXED BY sessions_created
                       WHERE s.created_at BETWEEN MAX(0, (SELECT at FROM fl)) AND {_EPOCH_MAX}
                         AND {_NO_ACTIVITY.format('s.id')} AND {_view_ok('s.id')} AND {_not_delegate('s.id')} AND {_source_ok('s.id')}
                       ORDER BY s.created_at DESC LIMIT ?1 + 0)
        UNION ALL
        SELECT * FROM (SELECT s.id, 0.0 FROM sessions s INDEXED BY sessions_created
                       WHERE s.created_at < 0 AND (SELECT at FROM fl) <= 0 AND {_NO_ACTIVITY.format('s.id')}
                         AND {_view_ok('s.id')} AND {_not_delegate('s.id')} AND {_source_ok('s.id')} LIMIT ?1 + 0)
        UNION ALL
        SELECT * FROM (SELECT s.id, 0.0 FROM sessions s INDEXED BY sessions_created
                       WHERE s.created_at > {_EPOCH_MAX} AND (SELECT at FROM fl) <= 0 AND {_NO_ACTIVITY.format('s.id')}
                         AND {_view_ok('s.id')} AND {_not_delegate('s.id')} AND {_source_ok('s.id')} LIMIT ?1 + 0)),
    t(id) AS (SELECT id FROM w ORDER BY at DESC LIMIT ?1 + 0),
    """ + _G_FROM_T
# The sessions created after ?1 (the tail past the last fold, by sessions_created).
_G_SINCE = """t(id) AS (SELECT id FROM sessions INDEXED BY sessions_created WHERE created_at > ?1),
    """ + _G_FROM_T
# The ?1 newest sessions by start (the sessions_created walk), for start-ordered listings (?4 is not read); with ?6
# set, only those ordered below ``(?6, ?7)``, the last row an earlier batch read (a later batch continues the walk).
_G_STARTED = f"""w(id, at) AS (
        SELECT s.id, s.created_at FROM sessions s INDEXED BY sessions_created
        WHERE {_view_ok('s.id')} AND (?6 IS NULL OR s.created_at < ?6 OR (s.created_at = ?6 AND s.id < ?7))
        ORDER BY s.created_at DESC, s.id DESC LIMIT ?1 + 0),
    t(id) AS (SELECT id FROM w ORDER BY at DESC, id DESC LIMIT ?1 + 0),
    """ + _G_FROM_T
# The compression components of the ids in the JSON array ?1: every session reached by climbing their continuation
# links, then every session reached down from those over continuation links. The recursive UNION drops a session
# already reached, so a cycle ends.
_G_COMPONENT = """up(sid) AS (
        SELECT j.value FROM json_each(?1) j
        UNION
        SELECT l.from_session_id FROM up CROSS JOIN links l ON l.session_id = up.sid
        WHERE l.kind = 'continuation' AND l.from_session_id IS NOT NULL),
    r(sid) AS (
        SELECT sid FROM up
        UNION
        SELECT l.session_id FROM r CROSS JOIN links l INDEXED BY links_from
        WHERE l.from_session_id = r.sid AND l.kind = 'continuation'),
    t(id) AS (SELECT sid FROM r GROUP BY sid),
    """ + _G_FROM_T
# The session ?1 and every session reached from it over continuation links, depth-capped at ?3: a superset of the
# continuation descendants (the caller applies the continuation rule to the edges).
_G_DESCENDANTS = """r(sid, depth) AS (
        SELECT ?1, 0
        UNION
        SELECT l.session_id, r.depth + 1 FROM r CROSS JOIN links l INDEXED BY links_from
        WHERE l.from_session_id = r.sid AND l.kind = 'continuation' AND r.depth < ?3),
    t(id) AS (SELECT sid FROM r GROUP BY sid),
    """ + _G_FROM_T
# The children of one session ?3: the sessions whose link names it.
_G_CHILDREN = """g(id) AS (
        SELECT s.id FROM links l INDEXED BY links_from CROSS JOIN sessions s ON s.id = l.session_id
        WHERE l.from_session_id = ?3)"""

# The node columns, in order (the projection above, then the two recency cells, the count probe and the walk key).
NODE_COLUMNS: tuple[str, ...] = (
    "id", "sid", "seg", "first_seq", "started", "title", "title_source", "ended_at", "end_reason",
    "next_start", "next_seq", "prev_segment", "link_kind", "link_from_session", "link_from_segment",
    "source", "created_source", "user_id", "session_key", "chat_id", "profile_name",
    "model_config_json", "cwd", "git_repo_root", "git_branch", "has_prompt", "model",
    "pinned", "archived", "hidden", "last_read_at", "activity_at", "created_via",
    "tail_msg_at", "rollup_msg_at", "has_min", "walk_key",
)

_CATALOG = _node_statement(
    "sessions.catalog", "", source=_ALL,
    reason="the listings, counts and sweeps read every session once (O(sessions) narrow rows, "
           "the store-wide pass these verbs make); per row every join is a primary-key or index seek and the "
           "message tail is the range past the row's rollup watermark",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
_NODES = _node_statement(
    "sessions.nodes", _G_IDS,
    reason="one row per requested id from the JSON array (a walk's frontier); every join is a primary-key or index "
           "seek and the message tail the range past the rollup watermark",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
_CHILDREN = _node_statement(
    "sessions.children", _G_CHILDREN,
    reason="the children of one session by links_from: bounded by one node's children",
    expect="links_from (from_session_id=?",
)
_RECENT_NODES = _node_statement(
    "sessions.recent_nodes", _G_RECENT,
    reason="the sidebar read: the rollup recency walk bounded by LIMIT plus the tail past the fold watermarks (new "
           "messages by rowid range, activity stamps and sessions by their indexes), grouped and cut to the ?1 newest; "
           "each candidate's joins are primary-key or index seeks",
    expect="session_rollup_recent",
    walk_key="(SELECT c.at FROM cand c WHERE c.sid = q.sid)",
)
_ACTIVITY_NODES = _node_statement(
    "sessions.activity_nodes", _G_ACTIVITY,
    reason="the recent browse's candidate walk: each part an ordered walk bounded by LIMIT (session_runtime_activity, "
           "sessions_created ranges); the merges sort at most four times LIMIT rows; each row's joins are primary-key "
           "or index seeks",
    expect="session_runtime_activity",
    walk_key=f"COALESCE(q.activity_at, {_trusted_start('q.started')})",
)
_DESCENDANT_NODES = _node_statement(
    "sessions.descendant_nodes", _G_DESCENDANTS,
    reason="a recursive walk of links_from from one session over continuation links, capped by depth; the CTE scans "
           "and the union's dedupe run over the reached rows only, and each row's joins are primary-key or index seeks",
    expect="links_from (from_session_id=? AND kind=?)",
)
_STARTED_NODES = _node_statement(
    "sessions.started_nodes", _G_STARTED,
    reason="an ordered walk of sessions_created bounded by LIMIT; the cut sorts at most LIMIT rows; each row's joins "
           "are primary-key or index seeks",
    expect="sessions_created",
    walk_key="q.started",
)
_COMPONENT_NODES = _node_statement(
    "sessions.component_nodes", _G_COMPONENT,
    reason="recursive walks up the links primary key and down links_from over continuation links from the requested "
           "ids; the CTE scans and the unions' dedupe run over the reached rows only, and each row's joins are "
           "primary-key or index seeks",
    expect="links_from (from_session_id=? AND kind=?)",
)
_SINCE_NODES = _node_statement(
    "sessions.since_nodes", _G_SINCE,
    reason="the sessions created after the last fold by a sessions_created range; each row's joins are seeks",
    expect="sessions_created",
)
# The writer connection's forms (state.db alone, no attached rollup): a write that walks the graph reads these.
_W_NODES = _node_statement(
    "sessions.nodes.writer", _G_IDS, rollup=False,
    reason="one row per requested id from the JSON array (a walk's frontier) inside a write; every join is a "
           "primary-key or index seek",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)
_W_CHILDREN = _node_statement(
    "sessions.children.writer", _G_CHILDREN, rollup=False,
    reason="the children of one session by links_from, inside a write",
    expect="links_from (from_session_id=?",
)
_W_CATALOG = _node_statement(
    "sessions.catalog.writer", "", rollup=False, source=_ALL,
    reason="a sweep inside a write reads every session once (O(sessions) narrow rows); per row "
           "every join is a primary-key or index seek",
    expect="SEARCH s USING PRIMARY KEY (id=?)",
)


def _on_writer(conn: Any) -> bool:
    """Whether ``conn`` is a state.db writer connection (no attached projections.db)."""
    return getattr(conn, "file", "read") != "read"


def _recency(sid: str, started: Any, *stamps: Any) -> Optional[float]:
    """``Node.last_active`` from its cells: the newest trusted stamp of ``stamps`` (activity, tail and rollup message
    times), else the trusted start; None when none is."""
    trusted = [v for v in stamps if v is not None and stored_instant(v, session_id=sid, field="last_active") is not None]
    if trusted:
        return float(max(trusted))
    instant = stored_instant(started, session_id=sid, field="started_at")
    return None if instant is None else instant.timestamp()


def _activity_statement(name: str, *, rollup: bool) -> str:
    """One session's four recency cells (start, activity stamp, tail and rollup message times), the cells
    ``Node.last_active`` reads, computed as the node statement computes them without its other joins."""
    joined = ("LEFT JOIN pj.session_rollup ru ON ru.session_id = q.sid"
              if rollup else "LEFT JOIN (SELECT NULL AS head_seq, NULL AS last_msg_at) ru ON 0")
    return sql_registry.declare(
        name, "user read",
        f"""SELECT q.started, r.activity_at, {_NEWEST}
        FROM (SELECT s.id AS sid, s.created_at AS started FROM sessions s
              WHERE s.id = (SELECT value FROM json_each(?1))) q
        LEFT JOIN session_runtime r ON r.session_id = q.sid
        {joined}""",
        reason="one session's recency by its primary key: the runtime and rollup rows by their primary keys and the "
               "message tail the range past the rollup watermark",
        expect="SEARCH s USING PRIMARY KEY (id=?)",
    )


_ACTIVITY = _activity_statement("sessions.activity", rollup=True)
_W_ACTIVITY = _activity_statement("sessions.activity.writer", rollup=False)


def last_active(conn: Any, sid: str) -> Optional[float]:
    """``nodes(conn, [sid])[sid].last_active()`` in one narrow statement; None for an absent id. The id is bound as
    :func:`nodes` binds it (a JSON array), so any id the node read answers, this read answers the same."""
    row = conn.execute(_W_ACTIVITY if _on_writer(conn) else _ACTIVITY, (json.dumps([sid]),)).fetchone()
    return None if row is None else _recency(sid, *row)


def recency_key(last_active: Optional[float]) -> tuple[bool, float]:
    """A recency as a descending sort key: a row with none ranks below every row with one."""
    return (last_active is not None, last_active or 0.0)


@dataclass
class Node:
    """One id's narrow facts (see the module docstring)."""

    cells: dict[str, Any]
    _config: Optional[dict[str, Any]] = field(default=None, repr=False)
    # The trusted start and recency, parsed from the node's own cells on first use (they are sort keys).
    _started: Optional[float] = field(default=None, repr=False)
    _last_active: Any = field(default=_UNREAD, repr=False)

    def __getitem__(self, key: str) -> Any:
        return self.cells[key]

    @property
    def id(self) -> str:
        return str(self.cells["id"])

    @property
    def ended_at(self) -> Optional[float]:
        return self.cells["ended_at"]

    @property
    def end_reason(self) -> Optional[str]:
        return self.cells["end_reason"]

    @property
    def parent_id(self) -> Optional[str]:
        return self.cells["link_from_session"]

    @property
    def config(self) -> dict[str, Any]:
        if self._config is None:
            self._config = parse_model_config(self.cells["model_config_json"])
        return self._config

    def marker(self, key: str) -> Optional[str]:
        value = self.config.get(key)
        return value if isinstance(value, str) and value.strip() else None

    @property
    def source(self) -> str:
        return self.cells["source"] or ""

    @property
    def archived(self) -> bool:
        return self.cells["archived"] is not None

    @property
    def started(self) -> float:
        if self._started is None:
            instant = stored_instant(self.cells["started"], session_id=self.id, field="started_at")
            self._started = instant.timestamp() if instant is not None else 0.0
        return self._started

    def last_active(self) -> Optional[float]:
        """The newest trusted activity stamp or stored message time, else a trusted start; None when none is."""
        if self._last_active is _UNREAD:
            c = self.cells
            self._last_active = _recency(self.id, c["started"], c["activity_at"], c["tail_msg_at"], c["rollup_msg_at"])
        return self._last_active

    def last_message_at(self) -> Optional[float]:
        """The newest trusted stored message time of this session, or None when it holds no message."""
        c = self.cells
        stamps = [v for v in (c["tail_msg_at"], c["rollup_msg_at"])
                  if v is not None and stored_instant(v, session_id=self.id, field="last_active") is not None]
        return float(max(stamps)) if stamps else None

    def unread(self) -> bool:
        """Unread when a message postdates ``last_read_at`` or ``last_read_at == 0``; NULL means read."""
        last_read = self.cells["last_read_at"]
        if last_read is None:
            return False
        return float(last_read) == 0.0 or (self.last_message_at() or 0.0) > float(last_read)

    def activity_or_start(self) -> float:
        stamp = self.cells["activity_at"]
        return float(stamp) if stamp is not None else self.started

    def is_fork_of_parent(self, *, include_reset: bool = False) -> bool:
        """A branch, delegate (or with ``include_reset`` reset) child of its parent, or a ``tool`` row; a marker counts
        only when it names the parent (a continuation inherits its parent's markers)."""
        if self.source == "tool":
            return True
        keys = _FORK_KEYS if include_reset else _FORK_KEYS[:2]
        markers = [self.config.get(key) for key in keys]
        parent = self.parent_id
        return parent in markers if parent else any(m is not None for m in markers)

    def has_any_fork_marker(self) -> bool:
        return any(self.config.get(key) is not None for key in _FORK_KEYS)


def _set(config: Mapping[str, Any], key: str) -> bool:
    """``key`` holds a value other than null and '' (legacy's ``COALESCE(json_extract(..), '') <> ''``)."""
    return config.get(key) not in (None, "")


def is_subagent_row(node: Node) -> bool:
    """A row a subagent created (legacy's ``_DELEGATE_CHILD_SQL``): its ``_delegate_from`` marker, or its creating
    surface (which the peer stamp never rewrites), unless it is a reset or a row the chat adopted."""
    config = node.config
    return ((_set(config, "_delegate_from") or (node["created_source"] or "") == "subagent")
            and config.get("_reset_from") is None and config.get("_chat_adopted") is None)


def is_worker_segment(node: Node) -> bool:
    """A worker run's own segment however an older row records it (legacy's ``_WORKER_PARENT_SQL``): created by or
    relabelled as ``subagent``, or carrying a ``_delegate_from`` marker, and not adopted by the chat."""
    return (((node["created_source"] or "") == "subagent" or node.source == "subagent"
             or _set(node.config, "_delegate_from")) and node.config.get("_chat_adopted") is None)


def chat_worker_edge(parent: Optional[Node], child: Node) -> bool:
    """``child`` is a row a subagent created under a chat (legacy's ``_CHAT_WORKER_EDGE_SQL``): never the chat's
    continuation; a worker's own segments continue each other."""
    return parent is not None and not is_worker_segment(parent) and is_subagent_row(child)


def _decode(rows: Iterable[Sequence[Any]]) -> list[Node]:
    return [Node(dict(zip(NODE_COLUMNS, row))) for row in rows]


def nodes(conn: Any, ids: Sequence[str], *, min_messages: int = 0) -> dict[str, Node]:
    """The nodes of ``ids`` (absent ids skipped), in one statement."""
    wanted = [str(i) for i in dict.fromkeys(ids) if i]
    if not wanted:
        return {}
    statement = _W_NODES if _on_writer(conn) else _NODES
    return {n.id: n for n in _decode(conn.execute(statement, (json.dumps(wanted), int(min_messages))).fetchall())}


def children_of(conn: Any, node: Node) -> list[Node]:
    """The child nodes of ``node``: the sessions linked to it."""
    statement = _W_CHILDREN if _on_writer(conn) else _CHILDREN
    return _decode(conn.execute(statement, (None, 0, node.id)).fetchall())


class Graph:
    """Nodes and the lineage rules over them. ``Graph(conn)`` reads every node of the store once
    (``sessions.catalog``: the stated store-wide verbs); ``Graph.lazy(conn)`` starts from the nodes a bounded read
    returned and reads any other node, or one node's children, when a rule first needs it. A bounded listing reads the
    compression components of a whole batch in one statement first (:meth:`prefetch_components`), so its chain rules
    then run on nodes already held."""

    def __init__(self, conn: Any, *, min_messages: int = 0) -> None:
        statement = _W_CATALOG if _on_writer(conn) else _CATALOG
        self.by_id: dict[str, Node] = {n.id: n for n in _decode(conn.execute(statement, (None, int(min_messages))))}
        self._conn: Any = None
        self._min = int(min_messages)
        self._children: Optional[dict[str, list[str]]] = None
        self._kids: dict[str, list[str]] = {}
        self._continuations: dict[str, list[str]] = {}

    @classmethod
    def lazy(cls, conn: Any, found: Optional[Mapping[str, Node]] = None, *, min_messages: int = 0) -> Graph:
        """A graph over nodes already read that reads the rest on demand through ``conn``."""
        graph = cls.__new__(cls)
        graph.by_id = dict(found) if found else {}
        graph._conn = conn
        graph._min = int(min_messages)
        graph._children = None
        graph._kids = {}
        graph._continuations = {}
        return graph

    @classmethod
    def of(cls, found: Mapping[str, Node]) -> Graph:
        """A closed graph over nodes already read (no further reads)."""
        return cls.lazy(None, found)

    def __contains__(self, sid: object) -> bool:
        return sid in self.by_id

    @property
    def is_lazy(self) -> bool:
        return self._conn is not None

    def add(self, found: Iterable[Node]) -> None:
        for node in found:
            self.by_id.setdefault(node.id, node)

    def prefetch(self, ids: Iterable[Optional[str]]) -> None:
        """Read the missing ones of ``ids`` in one statement (a lazy graph)."""
        missing = [sid for sid in dict.fromkeys(ids) if sid and sid not in self.by_id]
        if missing and self._conn is not None:
            self.add(nodes(self._conn, missing, min_messages=self._min).values())

    def get(self, sid: Optional[str]) -> Optional[Node]:
        if not sid:
            return None
        if sid not in self.by_id:
            self.prefetch([sid])
        return self.by_id.get(sid)

    def values(self) -> Iterable[Node]:
        return self.by_id.values()

    def prefetch_components(self, ids: Iterable[Optional[str]]) -> None:
        """Read the compression components of ``ids`` not yet held in one statement (a lazy graph): every node
        connected to them over continuation links, with each node's continuation children recorded."""
        missing = [sid for sid in dict.fromkeys(ids) if sid and sid not in self._continuations]
        if not missing or self._conn is None:
            return
        rows = self._conn.execute(_COMPONENT_NODES, (json.dumps(missing), int(self._min))).fetchall()
        found = _decode(rows)
        self.add(found)
        held = {n.id for n in found}
        out: dict[str, list[str]] = {sid: [] for sid in held}
        for node in sorted(found, key=lambda n: (n.started, n.id)):
            parent = node.parent_id
            if parent in out and node["link_kind"] == "continuation":
                out[parent].append(node.id)
        self._continuations.update(out)

    def continuation_kids(self, sid: str) -> list[str]:
        """The children of ``sid`` a compression chain can step to: from its prefetched component when held,
        else every child (the chain rules filter them)."""
        found = self._continuations.get(sid)
        return found if found is not None else self.kids(sid)

    def kids(self, sid: str) -> list[str]:
        """The child ids of ``sid``, in start order (a lazy graph reads them once per node)."""
        if self._conn is None:
            return self.children.get(sid, [])
        if sid not in self._kids:
            node = self.get(sid)
            found = sorted(children_of(self._conn, node), key=lambda n: (n.started, n.id)) if node else []
            self.add(found)
            self._kids[sid] = [n.id for n in found]
        return self._kids[sid]

    @property
    def children(self) -> dict[str, list[str]]:
        """Parent id -> child ids, in start order, over the nodes held."""
        if self._children is None:
            out: dict[str, list[str]] = {}
            for node in sorted(self.by_id.values(), key=lambda n: (n.started, n.id)):
                if (parent := node.parent_id) is not None:
                    out.setdefault(parent, []).append(node.id)
            self._children = out
        return self._children

    def continued_parent(self, node: Optional[Node]) -> Optional[str]:
        """The parent ``node`` continues over a compression edge, else None. A fork marker counts only when it names
        that parent: the continuation of a branch carries the branch's marker, which names an older session."""
        if node is None or not node.parent_id or node.is_fork_of_parent(include_reset=True):
            return None
        parent = self.get(node.parent_id)
        if parent is None or parent.end_reason != END_REASON_COMPRESSION:
            return None
        return parent.id

    def chain_root(self, sid: str) -> str:
        """The root of ``sid``'s compression lineage, climbing continued parents."""
        seen = [sid]
        while (parent := self.continued_parent(self.get(seen[-1]))) is not None and parent not in seen \
                and len(seen) < 1000:
            seen.append(parent)
        return seen[-1]

    def descent_child(self, node: Node) -> bool:
        """A child a resume or chain step descends into: no fork marker at all, no legacy reset child of a
        reset-ended parent on the same routing key, not a tool row."""
        if node.source == "tool" or node.has_any_fork_marker():
            return False
        parent = self.get(node.parent_id)
        if chat_worker_edge(parent, node):
            return False
        return not (parent is not None and parent.end_reason in RESET_REASONS and node["session_key"]
                    and node["session_key"] == parent["session_key"])

    def chain_step(self, current: str) -> Optional[str]:
        """The preferred continuation of ``current`` (compressed again first, then open, then most recently active)."""
        node = self.get(current)
        if node is None or node.end_reason != END_REASON_COMPRESSION:
            return None
        return chain_step(node, [self.by_id[c] for c in self.continuation_kids(current)], self.descent_child)

    def forward_chain(self, sid: str, cap: int = 1000) -> list[str]:
        chain = [sid]
        for _ in range(cap):
            child = self.chain_step(chain[-1])
            if child is None or child in chain:
                break
            chain.append(child)
        return chain

    def chain_members(self, sid: str) -> list[str]:
        """The node and every node reachable forward over compression-continuation edges."""
        members = [sid]
        for current in members:
            node = self.get(current)
            if node is None or node.end_reason != END_REASON_COMPRESSION:
                continue
            for child in self.continuation_kids(current):
                if child not in members and self.continued_parent(self.by_id[child]) == current:
                    members.append(child)
        return members

    def picker_members(self, sid: str) -> list[str]:
        """``chain_members`` without the rows a subagent created under a chat: the members a listing's search and
        recency read (legacy's list chain, main e31109918bc)."""
        members = [sid]
        for current in members:
            node = self.get(current)
            if node is None or node.end_reason != END_REASON_COMPRESSION:
                continue
            for child in self.continuation_kids(current):
                kid = self.by_id[child]
                if child not in members and self.continued_parent(kid) == current and not chat_worker_edge(node, kid):
                    members.append(child)
        return members

    def effective_last_active(self, sid: str) -> Optional[float]:
        stamps = [stamp for member in self.picker_members(sid)
                  if (stamp := self.by_id[member].last_active()) is not None]
        return max(stamps, default=None)


def nodes_since(conn: Any, at: float, *, min_messages: int = 0) -> list[Node]:
    """The nodes created after ``at``, in one read."""
    return _decode(conn.execute(_SINCE_NODES, (float(at), int(min_messages))).fetchall())


def bounded_nodes(conn: Any, *, recent: bool, limit: int, min_messages: int = 0,
                  archived: Optional[bool] = None, hidden: bool = True,
                  exclude_delegates: bool = False, push_min_messages: bool = True,
                  after: Optional[tuple[float, str]] = None) -> list[Node]:
    """The ``limit`` most recently active sessions (``recent``) or newest-started sessions, in one bounded read, each
    carrying the key the walk read it by (``walk_key``: the newest of its creation, activity and message times, or its
    start); ``archived`` False walks unarchived sessions only, True archived ones only, None every session; ``hidden``
    False leaves hidden sessions out. Both walks leave ?4 unread. ``after`` is the ``(walk_key, id)`` of the last row an
    earlier batch of the same walk read (:func:`walk_end`): the read continues past it instead of reading the earlier
    batch's rows again."""
    mode = 0 if archived is None else (2 if archived else 1)
    if recent:
        floor = int(min_messages) if push_min_messages else 0
        params: tuple[Any, ...] = (max(1, int(limit)), int(min_messages), mode, 0, int(hidden),
                                   int(exclude_delegates), floor, None if after is None else after[0],
                                   None if after is None else after[1])
        return _decode(conn.execute(_RECENT_NODES, params).fetchall())
    params = (max(1, int(limit)), int(min_messages), mode, 0, int(hidden),
              None if after is None else after[0], None if after is None else after[1])
    return _decode(conn.execute(_STARTED_NODES, params).fetchall())


def walk_end(found: Sequence[Node], *, recent: bool) -> tuple[float, str]:
    """The ``(walk_key, id)`` of the last row of a :func:`bounded_nodes` batch in its walk's order: a recency walk reads
    by key descending then id ascending, a start walk by start then id, both descending."""
    if recent:
        low = min(float(n["walk_key"]) for n in found)
        return low, max(n.id for n in found if float(n["walk_key"]) == low)
    return min((float(n["walk_key"]), n.id) for n in found)


def activity_nodes(conn: Any, *, limit: int, archived: Optional[bool] = None, hidden: bool = True,
                   exclude_delegates: bool = False, exclude_sources: Sequence[str] = ()) -> list[Node]:
    """The ``limit`` sessions ranked highest by ``Node.activity_or_start``, in one bounded read,
    each carrying that key as ``walk_key`` (so every admitted node not returned keys at most at the lowest one
    returned); ``archived`` and ``hidden`` filter as in :func:`bounded_nodes`; ``exclude_delegates`` leaves out the
    nodes whose config surely carries a ``_delegate_from`` marker (a node it keeps may still carry one);
    ``exclude_sources`` leaves out the sessions whose source is one of them."""
    mode = 0 if archived is None else (2 if archived else 1)
    params = (max(1, int(limit)), 0, mode, int(exclude_delegates), int(hidden), json.dumps(list(exclude_sources)))
    return _decode(conn.execute(_ACTIVITY_NODES, params).fetchall())


def descendant_nodes(conn: Any, session_id: str, depth: int) -> dict[str, Node]:
    """``session_id``'s session and the sessions its continuation links reach within ``depth`` hops, in one read."""
    return {n.id: n for n in _decode(conn.execute(_DESCENDANT_NODES, (session_id, 0, int(depth))).fetchall())}


def chain_step(parent: Optional[Node], children: Sequence[Node], descent: Callable[[Node], bool]) -> Optional[str]:
    """The preferred continuation among ``children`` of a compression-ended ``parent``."""
    if parent is None or parent.end_reason != END_REASON_COMPRESSION:
        return None
    candidates = [c for c in children if c.parent_id == parent.id and descent(c)]
    if not candidates:
        return None

    def rank(node: Node) -> int:
        if node.end_reason == END_REASON_COMPRESSION:
            return 0
        return 1 if node.ended_at is None else 2

    best = min(rank(c) for c in candidates)
    pool = [c for c in candidates if rank(c) == best]
    winner = max(pool, key=lambda n: (*recency_key(n.last_active()), n.started, n.id))
    return winner.id


def is_listable_child(graph: Mapping[str, Node] | Graph, node: Node) -> bool:
    """A picker-visible row: a root, a branch or reset child, or a legacy branched or reset child."""
    if node.parent_id is None or node.config.get("_branched_from") is not None or \
            node.config.get("_reset_from") is not None:
        return True
    parent = graph.get(node.parent_id)
    if parent is None:
        return False
    if parent.end_reason == "branched" and parent.ended_at is not None and node.started >= float(parent.ended_at):
        return True
    return bool(parent.end_reason in RESET_REASONS and node["session_key"]
                and node["session_key"] == parent["session_key"])


def delegate_children(graph: Graph, parent_ids: Sequence[str]) -> list[str]:
    """Delegate children of ``parent_ids`` walked recursively: a row whose ``_delegate_from`` marker names a frontier
    row, or that carries one under a frontier parent; the parents themselves never return, even over a marker cycle."""
    seeds = {sid for sid in parent_ids if sid}
    found = set(seeds)
    frontier = set(seeds)
    while frontier:
        # A lazy graph reads the frontier's children (links_from); a full one also finds a marker naming a non-parent.
        pool = ([graph.by_id[c] for f in sorted(frontier) for c in graph.kids(f)] if graph.is_lazy
                else list(graph.values()))
        step = {node.id for node in pool if node.id not in found and (marker := node.config.get(
            "_delegate_from")) is not None and ((isinstance(marker, str) and marker in frontier)
                                               or node.parent_id in frontier)}
        found |= step
        frontier = step
    return [sid for sid in found if sid not in seeds]
