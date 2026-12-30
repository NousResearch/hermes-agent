"""``RoutingRepository`` on the sqlite-v2 schema: the gateway routing index (``routes``), the route fences, the routing
peer of a session (``session_origins``), orphan repair, never-active pruning and the Telegram DM topic tables.

The index keeps each entry's text as given, with the ``$.session_id`` it names (text only) in ``routes.session_ref``,
so every per-session lookup, sweep and fence walks ``routes_session`` instead of parsing the index. A routing save is
skipped for a retired route: this store's own ``retired_session`` receipt of the entry's session for a ``main`` route,
or a route fence for the key's namespace that has not aged out. Route fences are ``state_meta`` rows keyed
``gateway.retired_route.v1.<namespace>:<id>`` (a JSON object: ``retired_at``, and ``expires`` for a sweep's fence);
the StateMetaRepository door reads them as stored. A whole-index save writes only the difference: an unchanged route
keeps its row as it was.

Peer, origin and orphan verbs read and stamp ``session_origins`` joined to ``sessions``; a missing row stamped by
``record_session_peer`` is inserted with the sessions repository's own statements, beside any retirement. Topic tables
exist from creation: ``prepare_topic_storage`` only records the topic schema version, and writes nothing once it is
recorded. A topic binding names its session in ``session_id`` and reads back as that id.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from typing import Any, Callable, ContextManager, Optional, TypeVar, cast

from persistence import JsonValue, SessionId, SessionRowMissing
from persistence.authority.vocabulary import RETRY_HORIZON_S
from persistence.conversation.sessions import RECOVERABLE_END_REASONS
from persistence.core.artifacts import SessionArtifacts
from persistence.gateway.routing import (
    END_REASON_SUPERSEDED_BY_REPAIR, ORPHAN_ADOPTION_MAX_GAP_S, PEER_RESET_END_REASONS, TOPIC_SCHEMA_META_KEY,
    NeverActivePrune, NeverActiveSession, OrphanReport, RecoveredPeerSession, TopicAlreadyLinked, TopicBinding,
    normalize_topic_profile_name, route_namespace,
)

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from .._holder import WRITE_PATIENCE_S
from .._lineage import resolve_session_id
from ..conversation._session_rows import build_record, read_rows, totals_loader
from ..conversation._session_writes import (
    _INSERT_ORIGIN, _INSERT_SESSION, _ORIGIN, _PRINCIPAL, _SET_SESSION_TITLE, LOCAL_PRINCIPAL, set_views,
)
from ..conversation.sessions import own_profile_name

__all__ = ["ROUTE_FENCE_PREFIX", "SQLiteV2RoutingRepository"]

T = TypeVar("T")

#: The ``state_meta`` key prefix of a route fence: ``<prefix><namespace>:<session id>``.
ROUTE_FENCE_PREFIX = "gateway.retired_route.v1."
# The first key past every fence key ('.' + 1 is '/'), so the fence range is an index range of state_meta's key.
_FENCE_END = "gateway.retired_route.v1/"
# The pre-sqlite-v2 local binding receipt a hand-off retires beside the creation receipt.
_LEGACY_LOCAL_PREFIX = "gateway.local_legacy.v1:"

# How many routes one save statement carries: json_each materializes one batch at a time.
_SAVE_BATCH = 5_000

_MSG = "('message','observation','compaction')"
_EPOCH_MAX = 4200000000
_RESET_REASONS = ", ".join(f"'{r}'" for r in sorted(PEER_RESET_END_REASONS))
_RECOVERABLE = ", ".join(f"'{r}'" for r in sorted(RECOVERABLE_END_REASONS))
_TITLE_RANK = {None: 2, "user": 2, "auto": 1, "derived": 0}


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"routing.{name}", cls, sql, **bound)


def _config(sid: str) -> str:
    """The session ``sid``'s current config text: its latest prefix entry, by an ordered seek of ``messages_edits``
    (``kind != 'message'`` restates that partial index's condition so the planner can take it)."""
    return f"""(SELECT x.model_config_json FROM prefixes x WHERE x.sha256 = (
        SELECT m.prefix_sha256 FROM messages m INDEXED BY messages_edits
        WHERE m.session_id = {sid} AND m.kind = 'prefix' AND m.kind != 'message' ORDER BY m.seq DESC LIMIT 1))"""


def _marker(config: str, key: str) -> str:
    """A fork marker of a config text: non-blank text, else NULL; malformed config text names none."""
    return (f"(CASE WHEN json_valid({config}) AND json_type({config}, '$.{key}') = 'text' "
            f"AND trim(json_extract({config}, '$.{key}')) != '' THEN 1 END)")


def _session_ref(entry: str) -> str:
    """The session a routing entry names: its ``$.session_id`` when that is text (raises on malformed JSON)."""
    return f"CASE WHEN json_type({entry}, '$.session_id') = 'text' THEN json_extract({entry}, '$.session_id') END"


def _retired(entry: str, ns: str) -> str:
    """Whether a save of the entry ``entry`` under a key of namespace ``ns`` is skipped. Other binds: ``:now``,
    ``:horizon``, ``:fence``. Each JSON read of a stored fence sits in a ``json_valid`` branch; the entry itself is
    read bare, so malformed entry text raises ``malformed JSON``."""
    return _retired_sid(f"json_extract({entry}, '$.session_id')", ns)


def _retired_sid(sid: str, ns: str) -> str:
    """:func:`_retired` over the entry's session id expression ``sid`` (read once by the caller)."""
    return f"""(
    ({ns} = 'main' AND EXISTS (SELECT 1 FROM receipts rr
        WHERE rr.key = 'retired_session:' || {sid} AND rr.kind = 'retired_session'))
    OR EXISTS (SELECT 1 FROM state_meta f
        WHERE f.key = :fence || {ns} || ':' || {sid}
          AND NOT CASE WHEN json_valid(f.value) THEN coalesce(json_extract(f.value, '$.expires')
                       AND json_extract(f.value, '$.retired_at') < :now - :horizon, 0) ELSE 0 END
          AND ({ns} != 'main' OR NOT EXISTS (SELECT 1 FROM sessions hs WHERE hs.id = {sid}))))"""


# ------------------------------------------------------------------ routing index

# The entry's session id is read once (``e``, one constant row) and every retirement seek uses it; an unchanged entry
# dirties no page, so its commit writes no WAL frame.
_UPSERT = _q("upsert", "hot write", f"""INSERT INTO routes(route_scope, session_key, entry_text, session_ref,
    updated_at)
    SELECT :scope, :key, :entry, {_session_ref(':entry')}, :now
    FROM (SELECT json_extract(:entry, '$.session_id') AS sid) e WHERE NOT {_retired_sid('e.sid', ':ns')}
    ON CONFLICT(route_scope, session_key) DO UPDATE SET entry_text = excluded.entry_text,
        session_ref = excluded.session_ref, updated_at = excluded.updated_at
    WHERE routes.entry_text IS NOT excluded.entry_text""",
             reason="the scan is of one constant row (the entry's session id); each retirement probe is a primary-key "
                    "or unique-index seek", expect="SEARCH rr USING PRIMARY KEY (key=?)")

# The stored entry of one key, read on a pooled reader before the upsert (ruling V, G9): an entry equal to it would be
# no change (the upsert's guard leaves the row as it is, and a retired key inserts nothing), so the call takes no writer.
_CURRENT = _q("upsert.current", "hot read",
              "SELECT entry_text FROM routes WHERE route_scope = ?1 AND session_key = ?2",
              reason="one route by its (route_scope, session_key) unique index",
              expect="SEARCH routes USING INDEX sqlite_autoindex_routes_1 (route_scope=? AND session_key=?)")

_W_KEY = "json_extract(w.value, '$.key')"
_W_ENTRY = "json_extract(w.value, '$.entry')"
_W_NS = "json_extract(w.value, '$.ns')"
_JSON_BATCH = "one row per route of the caller's save batch (the JSON array, at most _SAVE_BATCH routes)"

_RETIRED_MANY = _q("retired_many", "maintenance",
                   f"SELECT json_group_array({_W_KEY}) FROM json_each(:wanted) w WHERE {_retired(_W_ENTRY, _W_NS)}",
                   reason=_JSON_BATCH + ", each judged by primary-key and unique-index seeks", expect="SCAN w")

_SAVE_DELETE = _q("save.delete", "maintenance", """DELETE FROM routes WHERE route_scope = :scope
    AND (session_key NOT IN (SELECT value FROM json_each(:keys))
         OR session_key IN (SELECT value FROM json_each(:retired)))""",
                  reason="the routing scope's rows by the (route_scope, session_key) index range, each probed against "
                         "the save's key lists", expect="SCAN json_each")

_SAVE_UPSERT = _q("save.upsert", "maintenance", f"""INSERT INTO routes(route_scope, session_key, entry_text,
    session_ref, updated_at)
    SELECT :scope, {_W_KEY}, {_W_ENTRY}, {_session_ref(_W_ENTRY)}, :now FROM json_each(:wanted) w
    WHERE {_W_KEY} NOT IN (SELECT value FROM json_each(:retired))
    ON CONFLICT(route_scope, session_key) DO UPDATE SET entry_text = excluded.entry_text,
        session_ref = excluded.session_ref, updated_at = excluded.updated_at
    WHERE routes.entry_text IS NOT excluded.entry_text""", reason=_JSON_BATCH, expect="SCAN w")

_ROUTE_RETIRED = _q("route_retired", "hot read", f"SELECT {_retired(':entry', ':ns')}")

_LOAD = _q("load", "user read",
           "SELECT session_key, entry_text FROM routes INDEXED BY sqlite_autoindex_routes_1 WHERE route_scope = ?1")

_ENTRY_FOR_SESSION = _q("entry_for_session", "hot read",
                        "SELECT entry_text FROM routes INDEXED BY routes_session WHERE session_ref = ?1 ORDER BY rowid "
                        "LIMIT 1")

_ROUTES_OF = _q("routes_of", "maintenance", """SELECT r.rowid, r.session_key, r.session_ref FROM json_each(?1) j
    CROSS JOIN routes r INDEXED BY routes_session ON r.session_ref = j.value""",
                reason="one row per session id of the caller's list (the JSON array), each a routes_session seek",
                expect="SCAN j")

_DROP_ROUTE = _q("drop", "maintenance", "DELETE FROM routes WHERE rowid = ?1")

_SWEEP = _q("sweep", "maintenance", "DELETE FROM routes WHERE session_ref IN (SELECT value FROM json_each(?1))",
            reason="the caller's session ids (the JSON array), each a routes_session seek", expect="SCAN json_each")

# ------------------------------------------------------------------ route fences

_RECLAIM = _q("fence.reclaim", "maintenance", """DELETE FROM state_meta INDEXED BY sqlite_autoindex_state_meta_1
    WHERE key >= ?1 AND key < ?2
      AND json_valid(value) AND json_extract(value, '$.retired_at') < ?3 AND json_extract(value, '$.expires')""")

_HELD = _q("fence.held", "maintenance", """SELECT j.value FROM json_each(?1) j
    WHERE EXISTS (SELECT 1 FROM sessions s WHERE s.id = j.value)""",
           reason="one row per fenced id (the JSON array), each a primary-key seek", expect="SCAN j")

# A permanent fence (like the topic schema version) replaces whatever is stored; a sweep's (``expires``) fence
# replaces only another sweep's, so it never shortens a permanent one.
_META_SET = _q("meta.set", "maintenance", """INSERT INTO state_meta(key, value) VALUES (?1, ?2)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value""")
_FENCE_EXPIRING = _q("fence.expiring", "maintenance", """INSERT INTO state_meta(key, value) VALUES (?1, ?2)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value
    WHERE json_valid(state_meta.value) AND json_extract(state_meta.value, '$.expires')""")

# ------------------------------------------------------------------ routing peers

_PEER_COLUMNS = ("source", "session_key", "user_id", "chat_id", "chat_type", "thread_id")
# The read-first check of record_session_peer: the origin of the session the id names, in one statement.
_ORIGIN_READ_RESOLVED = _q("peer.read_resolved", "hot read", f"""SELECT {', '.join('o.' + c for c in _PEER_COLUMNS)},
    o.display_name, o.origin_text, o.transport_profile FROM session_origins o
    WHERE o.session_id = (SELECT s.id FROM sessions s WHERE s.id = ?1)""")

_STAMP_SET = """source = ?2, session_key = ?3, user_id = ?4, chat_id = ?5, chat_type = ?6, thread_id = ?7,
        display_name = COALESCE(?8, display_name), origin_text = COALESCE(?9, origin_text),
        transport_profile = COALESCE(?10, transport_profile), updated_at = ?11"""
_STAMP = _q("peer.stamp", "hot write", f"UPDATE session_origins SET {_STAMP_SET} WHERE session_id = ?1")
_STAMP_MANY = _q("peer.stamp_many", "user read",
                 f"UPDATE session_origins SET {_STAMP_SET} WHERE session_id IN (SELECT value FROM json_each(?1))",
                 reason="the stamped compression chain (the JSON array), each a primary-key seek",
                 expect="USING PRIMARY KEY (session_id=?)")

def _json_set(config: str, key: str) -> str:
    """A config text's ``key`` holds a value other than JSON null and '' (legacy's ``COALESCE(json_extract(..), '')
    <> ''``); malformed config text holds none."""
    return f"(json_valid({config}) AND COALESCE(json_extract({config}, '$.{key}'), '') <> '')"


def _json_absent(config: str, key: str) -> str:
    """A config text's ``key`` is absent or JSON null (legacy's ``json_extract(..) IS NULL``)."""
    return f"NOT (json_valid({config}) AND json_extract({config}, '$.{key}') IS NOT NULL)"


# A chat's subagent-created row (``chain.id``, its parent ``p``): a row a subagent created (no ``_reset_from`` and not
# adopted by the chat) under a parent that is no worker run's own segment (legacy's ``_CHAT_WORKER_EDGE_SQL``). The
# continuation it took holds no ``_delegate_from`` marker, so its creating surface is what names it.
_CHAT_WORKER_EDGE = f"""(COALESCE((SELECT co.created_source FROM session_origins co WHERE co.session_id = chain.id), '')
              = 'subagent' AND {_json_absent(_config('chain.id'), '_chat_adopted')}
          AND NOT ((COALESCE((SELECT po.created_source FROM session_origins po WHERE po.session_id = p.id), '') = 'subagent'
                    OR COALESCE((SELECT po.source FROM session_origins po WHERE po.session_id = p.id), '') = 'subagent'
                    OR {_json_set(_config('p.id'), '_delegate_from')})
                   AND {_json_absent(_config('p.id'), '_chat_adopted')}))"""

# A session and its compression ancestors: each hop the parent of a continuation edge whose parent ended by
# compression, the child no fork (branch, delegate or reset marker), no ``tool`` row and no row a subagent created
# under a chat. No depth limit: the UNION drops an id already walked, so a loop of links ends it.
_COMPRESSION_ANCESTORS = _q("peer.ancestors", "user read", f"""WITH RECURSIVE chain(id) AS (
        SELECT ?1
        UNION
        SELECT l.from_session_id FROM chain CROSS JOIN links l ON l.session_id = chain.id
        CROSS JOIN sessions p ON p.id = l.from_session_id
        WHERE l.kind = 'continuation' AND p.end_reason = 'compression'
          AND COALESCE((SELECT co.source FROM session_origins co WHERE co.session_id = chain.id), '') != 'tool'
          AND {_marker(_config('chain.id'), '_branched_from')} IS NULL
          AND {_marker(_config('chain.id'), '_delegate_from')} IS NULL
          AND {_marker(_config('chain.id'), '_reset_from')} IS NULL
          AND NOT {_CHAT_WORKER_EDGE})
    SELECT id FROM chain""",
                            reason="recursive walk up one compression chain: the queue holds the chain's sessions "
                                   "only, each hop a primary-key seek",
                            expect="SEARCH l USING PRIMARY KEY (session_id=?)")

# Every creation receipt whose current target is one of the stamped rows and now carries another route.
_MOVED = _q("peer.moved", "user read", """SELECT substr(r.key, 8), r.result_json, j.value
    FROM json_each(?1) j CROSS JOIN session_origins o ON o.session_id = j.value
    CROSS JOIN receipts r ON r.key >= 'create:' AND r.key < 'create;' AND r.kind = 'create'
    WHERE r.r_target = j.value
      AND o.session_key IS NOT NULL AND o.session_key IS NOT r.r_route""",
            reason="the creation receipts (one key range, one per local conversation) against the stamped "
                   "chain: a rare explicit repoint to a messaging lane",
            expect="SCAN j")
_LANE = _q("peer.lane", "user read", """UPDATE session_origins SET
        (session_key, source, user_id, chat_id, chat_type, thread_id, display_name, origin_text, transport_profile) =
        (SELECT session_key, source, user_id, chat_id, chat_type, thread_id, display_name, origin_text,
                transport_profile FROM session_origins WHERE session_id = ?1), updated_at = ?3
    WHERE session_id IN (SELECT value FROM json_each(?2)) AND session_id != ?1""",
           reason="the segments of one local conversation (the receipt's lineage), each a primary-key seek",
           expect="USING PRIMARY KEY (session_id=?)")
_ENDS_OF = _q("peer.ends_of", "user read", """SELECT j.value, s.end_reason FROM json_each(?1) j
    LEFT JOIN sessions s ON s.id = j.value ORDER BY j.key""",
               reason="the segments of one local conversation (the receipt's lineage), each a primary-key seek",
               expect="SCAN j")
_TITLE_OF = _q("peer.title_of", "user read", "SELECT title, title_source FROM sessions WHERE id = ?1")
_HIDDEN_OF = _q("peer.hidden_of", "user read", """SELECT v.hidden FROM sessions s
    CROSS JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id WHERE s.id = ?1""")
_CLEAR_TITLES = _q("peer.clear_titles", "user read",
                   "UPDATE sessions SET title = NULL, title_source = NULL WHERE id IN (?1, ?2)")
from ..authority._bindings_lineage import _DROP_META as _DROP_LEGACY_RECEIPT, _DROP_RECEIPT

# ------------------------------------------------------------------ peer recovery

_RECENCY = "COALESCE((SELECT r.activity_at FROM session_runtime r WHERE r.session_id = s.id), s.created_at)"
_HAS_MESSAGES = f"EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})"
# Gateway recovery never lands on a delegate child (a delegation edge, a delegate marker, or a row a subagent
# created), unless the row is a /new continuation or a chat the user adopted.
_DELEGATE_CHILD = f"""((EXISTS (SELECT 1 FROM links dk WHERE dk.session_id = s.id AND dk.kind = 'delegation')
        OR {_marker(_config('s.id'), '_delegate_from')} IS NOT NULL OR COALESCE(o.created_source, '') = 'subagent')
     AND {_marker(_config('s.id'), '_reset_from')} IS NULL
     AND NOT (json_valid({_config('s.id')}) AND json_type({_config('s.id')}, '$._chat_adopted') IS NOT NULL))"""
_RECOVERABLE_ROW = f"""(s.ended_at IS NULL OR s.end_reason IN ({_RECOVERABLE})
     OR EXISTS (SELECT 1 FROM handoffs h WHERE h.session_id = s.id AND h.state = 'completed'))"""

_PEER_BY_KEY = _q("peer.by_key", "user read", f"""SELECT s.id, {_HAS_MESSAGES} AS has_messages
    FROM session_origins o INDEXED BY session_origins_key CROSS JOIN sessions s ON s.id = o.session_id
    WHERE o.session_key = ?1 AND o.source = ?2 AND NOT {_DELEGATE_CHILD} AND {_RECOVERABLE_ROW}
      AND NOT EXISTS (SELECT 1 FROM peer_boundaries pb
                      WHERE pb.source = o.source AND pb.session_key = o.session_key
                        AND pb.end_reason IN ({_RESET_REASONS}) AND pb.at > {_RECENCY})
      AND NOT EXISTS (SELECT 1 FROM session_origins bo INDEXED BY session_origins_key
                      CROSS JOIN sessions b ON b.id = bo.session_id
                      WHERE bo.session_key = o.session_key AND bo.source = o.source AND b.ended_at IS NOT NULL
                        AND b.end_reason IN ({_RESET_REASONS}) AND b.ended_at > {_RECENCY})
    ORDER BY has_messages DESC, {_RECENCY} DESC LIMIT 1""",
                  reason="one peer's rows by session_origins_key (every row this key ever named), each fenced by the "
                         "peer's boundaries (primary-key range) and its ended rows; the order is a sort of that set",
                  expect="session_origins_key (session_key=?)")


def _peer_by_tuple(name: str, chat: str) -> str:
    """The tuple arm over one source's rows, by chat (``chat`` names the index arm)."""
    fence = "(:owner IS NULL OR COALESCE({a}.profile_name, :owner) = :owner)"
    return _q(name, "user read", f"""SELECT s.id FROM session_origins o CROSS JOIN sessions s ON s.id = o.session_id
    WHERE {chat} AND o.source = :source
      AND COALESCE(o.user_id, '') = COALESCE(:user, '') AND COALESCE(o.chat_type, '') = COALESCE(:chat_type, '')
      AND COALESCE(o.thread_id, '') = COALESCE(:thread, '') AND {fence.format(a='o')}
      AND NOT {_DELEGATE_CHILD} AND {_RECOVERABLE_ROW} AND {_HAS_MESSAGES}
      AND NOT EXISTS (SELECT 1 FROM session_origins bo CROSS JOIN sessions b ON b.id = bo.session_id
                      WHERE {chat.replace('o.', 'bo.')} AND bo.source = o.source
                        AND COALESCE(bo.user_id, '') = COALESCE(o.user_id, '')
                        AND COALESCE(bo.chat_type, '') = COALESCE(o.chat_type, '')
                        AND COALESCE(bo.thread_id, '') = COALESCE(o.thread_id, '') AND {fence.format(a='bo')}
                        AND b.ended_at IS NOT NULL AND b.end_reason IN ({_RESET_REASONS})
                        AND b.ended_at > {_RECENCY})
    ORDER BY {_RECENCY} DESC LIMIT 1""",
              reason="one source's rows of one chat (session_origins_chat), or of no chat (session_origins_source); "
                     "the order is a sort of that set", expect="SEARCH o USING INDEX session_origins_")


_PEER_BY_CHAT = _peer_by_tuple("peer.by_chat", "o.source = :source COLLATE NOCASE AND o.chat_id = :chat")
_PEER_BY_NO_CHAT = _peer_by_tuple("peer.by_no_chat", "COALESCE(o.chat_id, '') = ''")

_FOR_ORIGIN = _q("origin.sessions", "hot read", """SELECT o.session_id, o.user_id
    FROM session_origins o INDEXED BY session_origins_chat CROSS JOIN sessions s ON s.id = o.session_id
    WHERE o.source = ?1 COLLATE NOCASE AND o.chat_id = ?2 AND o.session_key IS NOT NULL AND s.ended_at IS NULL
      AND (?3 IS NULL OR COALESCE(o.thread_id, '') = ?3)
    ORDER BY s.created_at DESC""",
                 reason="one chat's sessions by session_origins_chat; the order is a sort of that set",
                 expect="session_origins_chat (source=? AND chat_id=?)")

# ------------------------------------------------------------------ orphans


def _last_active(sid: str, started: str) -> str:
    """The freshest of a session's activity stamp and its newest message entry, else its start (out-of-window cells
    skipped)."""
    return f"""COALESCE((SELECT MAX(v.at) FROM (
        SELECT r.activity_at AS at FROM session_runtime r WHERE r.session_id = {sid}
        UNION ALL SELECT MAX(m.created_at) FROM messages m WHERE m.session_id = {sid} AND m.kind IN {_MSG}) v
        WHERE v.at BETWEEN 0 AND {_EPOCH_MAX}),
      CASE WHEN {started} BETWEEN 0 AND {_EPOCH_MAX} THEN {started} END)"""


_ORPHANS = _q("orphans", "admin", f"""SELECT s.id, o.source, o.user_id, s.created_at,
        CASE WHEN k.kind IN ('continuation', 'reset') THEN k.from_session_id END, o.profile_name,
        {_last_active('s.id', 's.created_at')},
        (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})
    FROM sessions s LEFT JOIN session_origins o ON o.session_id = s.id LEFT JOIN links k ON k.session_id = s.id
    WHERE o.session_key IS NULL AND COALESCE(o.source, '') != 'tool'
      AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})
      AND COALESCE(k.kind, '') NOT IN ('branch', 'delegation')
      AND {_marker(_config('s.id'), '_branched_from')} IS NULL AND {_marker(_config('s.id'), '_delegate_from')} IS NULL
    ORDER BY s.created_at, s.id""",
              reason="the repair scan reads every session once (O(sessions), a rare admin verb); the order is a sort "
                     "of the orphans found", expect="SCAN s")

# The donors of a batch of orphans, one row each: ?1 holds [orphan id, parent id or null, source, user id, start,
# last active, effective owner] per orphan; ?2 is the store owner, ?3 the contiguity window. A lineage donor is the
# keyed parent of the orphan's source; contiguity donors are at most two user-compatible keyed rows of its source that
# fell quiet inside the window and before the orphan's last activity, newest first.
_DONOR_FENCE = "(?2 IS NULL OR COALESCE({a}.profile_name, ?2) = j.value ->> 6)"
_DONORS = _q("orphans.donors", "admin", f"""SELECT j.value ->> 0,
        (SELECT json_array(d.session_id, d.session_key) FROM session_origins d
         WHERE j.value ->> 1 IS NOT NULL AND d.session_id = j.value ->> 1 AND d.session_key IS NOT NULL
           AND COALESCE(d.source, '') = COALESCE(j.value ->> 2, '') AND {_DONOR_FENCE.format(a='d')}),
        (SELECT json_group_array(json_array(c.id, c.session_key)) FROM (
            SELECT d.session_id AS id, d.session_key, {_last_active('d.session_id', 'ds.created_at')} AS la
            FROM session_origins d INDEXED BY session_origins_source CROSS JOIN sessions ds ON ds.id = d.session_id
            WHERE j.value ->> 1 IS NULL AND d.source = j.value ->> 2 AND d.session_key IS NOT NULL
              AND d.session_id != j.value ->> 0
              AND (COALESCE(d.user_id, '') = '' OR COALESCE(j.value ->> 3, '') = '' OR d.user_id = j.value ->> 3)
              AND {_DONOR_FENCE.format(a='d')}
              AND la BETWEEN (j.value ->> 4) - ?3 AND (j.value ->> 4) + ?3 AND la < j.value ->> 5
            ORDER BY la DESC LIMIT 2) c)
    FROM json_each(?1) j""",
              reason="one row per orphan (the JSON array the repair scan found); a contiguity search reads its "
                     "source's keyed rows (session_origins_source), sorted by recency",
              expect="SCAN j")

_ADOPT_READ = _q("adopt.read", "admin", """SELECT o.session_key, o.chat_id, o.chat_type, o.thread_id, o.user_id,
    o.origin_text, o.display_name, o.source, o.profile_name
    FROM sessions s CROSS JOIN session_origins o ON o.session_id = s.id WHERE s.id = ?1""")
_ADOPT_STAMP = _q("adopt.stamp", "admin", """UPDATE session_origins SET session_key = ?2,
        chat_id = COALESCE(chat_id, ?3), chat_type = COALESCE(chat_type, ?4), thread_id = COALESCE(thread_id, ?5),
        user_id = COALESCE(user_id, ?6), origin_text = COALESCE(origin_text, ?7),
        display_name = COALESCE(display_name, ?8), updated_at = ?9
    WHERE session_id = ?1 AND session_key IS NULL""")
# An existing edge keeps its parent; one whose parent was deleted (``ON DELETE SET NULL``) takes the donor.
_ADOPT_LINK = _q("adopt.link", "admin", """INSERT INTO links(session_id, kind, from_session_id, created_at)
    VALUES (?1, 'continuation', ?2, ?3)
    ON CONFLICT(session_id) DO UPDATE SET from_session_id = excluded.from_session_id
    WHERE links.from_session_id IS NULL""")
_ADOPT_RETIRE = _q("adopt.retire", "admin",
                   "UPDATE sessions SET ended_at = COALESCE(ended_at, ?2), end_reason = ?3 WHERE id = ?1")

# ------------------------------------------------------------------ never-active rows

_NEVER_ACTIVE = _q("never_active", "maintenance", f"""SELECT s.id, o.session_key, o.source, o.chat_id, o.chat_type,
        o.user_id, s.created_at
    FROM session_origins o INDEXED BY session_origins_key CROSS JOIN sessions s ON s.id = o.session_id
    WHERE o.session_key IS NOT NULL AND s.ended_at IS NULL AND s.title IS NULL AND s.created_at < ?1
      AND NOT EXISTS (SELECT 1 FROM session_runtime r WHERE r.session_id = s.id AND r.activity_at IS NOT NULL)
      AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})
      AND NOT EXISTS (SELECT 1 FROM usage u INDEXED BY usage_session WHERE u.session_id = s.id
                      AND u.entry IN ('call', 'absolute')
                      AND (u.api_calls > 0 OR u.input_tokens > 0 OR u.output_tokens > 0))
      AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id)
      AND NOT EXISTS (SELECT 1 FROM session_views v WHERE v.session_id = s.id
                      AND v.principal_id = s.owner_principal_id AND (v.pinned = 1 OR v.archived IS NOT NULL))
    ORDER BY s.created_at""",
                    reason="every keyed session once by session_origins_key (O(keyed sessions), a maintenance sweep), "
                           "each probe a seek; the order is a sort of the candidates",
                    expect="SEARCH o USING INDEX session_origins_key (session_key>?)")

# Each candidate's own creation receipt, and the receipt of the conversation its origin's chat id names.
_LOCAL_RECEIPTS = _q("never_active.local", "maintenance", """SELECT j.value,
        (SELECT r.result_json FROM receipts r WHERE r.key = 'create:' || j.value AND r.kind = 'create'),
        (SELECT o.chat_id FROM session_origins o WHERE o.session_id = j.value),
        (SELECT r.result_json FROM session_origins o CROSS JOIN receipts r ON r.key = 'create:' || o.chat_id
         WHERE o.session_id = j.value AND r.kind = 'create')
    FROM json_each(?1) j""", reason="one row per candidate (the JSON array), each a primary-key seek",
                      expect="SCAN j")

_ROUTED = _q("routed", "maintenance",
             "SELECT session_ref FROM routes WHERE session_ref IN (SELECT value FROM json_each(?1))",
             reason="the routes of the caller's ids (the JSON array), each a routes_session seek",
             expect="SCAN json_each")

# The routes naming each candidate, one row per route, as the candidate's id.
_PRUNE_ROUTED = _q("never_active.routed", "maintenance", """SELECT j.value FROM json_each(?1) j
    CROSS JOIN routes r INDEXED BY routes_session ON r.session_ref = j.value""",
                   reason="one row per candidate (the JSON array), each a routes_session seek for its id",
                   expect="SCAN j")

# ------------------------------------------------------------------ Telegram DM topics

from ..housekeeping.projections_maint import bump_session_projection_revision
from ..housekeeping.state_meta import _GET as _META_GET
_MODE_UPSERT = _q("topic.mode_upsert", "user read", """INSERT INTO topic_modes(profile_name, chat_id, user_id, enabled,
        activated_at, updated_at, has_topics_enabled, allows_users_to_create_topics, capability_checked_at)
    VALUES (?1, ?2, ?3, 1, ?4, ?4, ?5, ?6, ?4)
    ON CONFLICT(profile_name, chat_id) DO UPDATE SET user_id = excluded.user_id, enabled = 1,
        updated_at = excluded.updated_at, has_topics_enabled = excluded.has_topics_enabled,
        allows_users_to_create_topics = excluded.allows_users_to_create_topics,
        capability_checked_at = excluded.capability_checked_at""")
_MODE_OFF = _q("topic.mode_off", "user read",
               "UPDATE topic_modes SET enabled = 0, updated_at = ?3 WHERE profile_name = ?1 AND chat_id = ?2")
_CLEAR_CHAT = _q("topic.clear_chat", "user read", "DELETE FROM topic_bindings WHERE profile_name = ?1 AND chat_id = ?2")
_MODE_ENABLED = _q("topic.enabled", "hot read",
                   "SELECT enabled FROM topic_modes WHERE profile_name = ?1 AND chat_id = ?2 AND user_id = ?3")
_DELETE_BINDING = _q("topic.delete", "user read",
                     "DELETE FROM topic_bindings WHERE profile_name = ?1 AND chat_id = ?2 AND thread_id = ?3")
_CHAT_HAS_BINDING = _q("topic.chat_has", "user read",
                       "SELECT 1 FROM topic_bindings WHERE profile_name = ?1 AND chat_id = ?2 LIMIT 1")

# A binding reads back as the session it was bound with.
_BINDING_COLUMNS = ("profile_name, chat_id, thread_id, user_id, session_key, session_id, managed_mode, linked_at, "
                    "updated_at")
# The binding of a session id.
_OF_SESSION = "session_id = ?1"
_BINDING = _q("topic.binding", "hot read", f"""SELECT {_BINDING_COLUMNS} FROM topic_bindings
    WHERE profile_name = ?1 AND chat_id = ?2 AND thread_id = ?3""")
_CHAT_BINDINGS = _q("topic.chat_bindings", "user read", f"""SELECT {_BINDING_COLUMNS} FROM topic_bindings
    WHERE profile_name = ?1 AND chat_id = ?2 ORDER BY updated_at DESC""",
                    reason="one chat's bindings by the primary-key prefix; the order is a sort of that chat's set",
                    expect="SEARCH topic_bindings USING PRIMARY KEY (profile_name=? AND chat_id=?)")
_SESSION_BINDING = _q("topic.session_binding", "hot read",
                      f"SELECT {_BINDING_COLUMNS} FROM topic_bindings WHERE {_OF_SESSION} LIMIT 1")
_SESSION_LINKED = _q("topic.session_linked", "hot read",
                     f"SELECT EXISTS (SELECT 1 FROM topic_bindings WHERE {_OF_SESSION})")
_SESSION_LINK_OF = _q("topic.link_of", "user read",
                      f"SELECT profile_name, chat_id, thread_id FROM topic_bindings WHERE {_OF_SESSION}")
_UNLINK_SESSION = _q("topic.unlink", "user read", f"DELETE FROM topic_bindings WHERE {_OF_SESSION}")
_BOUND_TO = _q("topic.bound_to", "user read", """SELECT session_id FROM topic_bindings
    WHERE profile_name = ?1 AND chat_id = ?2 AND thread_id = ?3""")
_BIND = _q("topic.bind", "user read", """INSERT INTO topic_bindings(profile_name, chat_id, thread_id, user_id,
        session_key, session_id, managed_mode, linked_at, updated_at)
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?8)
    ON CONFLICT(profile_name, chat_id, thread_id) DO UPDATE SET user_id = excluded.user_id,
        session_key = excluded.session_key, session_id = excluded.session_id,
        managed_mode = excluded.managed_mode, updated_at = excluded.updated_at""")


# ------------------------------------------------------------------ helpers


def _decoded(raw: Any) -> Optional[dict[str, Any]]:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _receipt_ids(raw: Any, owner: str) -> Optional[set[str]]:
    """Every id a creation receipt names (its owner, lineage and current target), None for an undecodable one."""
    receipt = _decoded(raw)
    if receipt is None:
        return None
    lineage = receipt.get("lineage", [owner])
    ids = {owner, *(sid for sid in lineage if isinstance(sid, str))} if isinstance(lineage, list) else {owner}
    entry = receipt.get("entry")
    target = entry.get("session_id") if isinstance(entry, dict) else None
    if isinstance(target, str) and target:
        ids.add(target)
    return ids


def _local_conversation(sid: str, own: Any, chat: Optional[str], chat_receipt: Any) -> set[str]:
    """The ids of the local conversation ``sid`` belongs to (``authority._local.local_lineage_ids`` over pre-read
    receipts): its own creation receipt's, else the one its origin's chat id names when that lists ``sid``."""
    if own is not None:
        return _receipt_ids(own, sid) or {sid}
    if chat and chat != sid and chat_receipt is not None:
        receipt = _decoded(chat_receipt)
        lineage = (receipt or {}).get("lineage", [chat])
        if receipt is not None and isinstance(lineage, list) and sid in lineage:
            return _receipt_ids(chat_receipt, chat) or {sid}
    return {sid}


def _segment_root(conn: Any, segments: list[str], target: str) -> str:
    """The first row of ``target``'s ``/new`` segment: back through the compressions behind it."""
    if target not in segments:
        return target
    ends = dict(conn.execute(_ENDS_OF, (json.dumps(segments),)).fetchall())
    index = segments.index(target)
    while index > 0 and ends.get(segments[index - 1]) == "compression":
        index -= 1
    return segments[index]


def _title_follows_head(conn: Any, owner: str, head: str, now: float) -> None:
    """The conversation's name moves to its head over a title of lower provenance there; an equal-rank name the head
    carries stays. The owner's hidden flag goes with it."""
    if head == owner:
        return
    row = conn.execute(_TITLE_OF, (owner,)).fetchone()
    kept = conn.execute(_TITLE_OF, (head,)).fetchone()
    if row is None or not row[0] or kept is None:
        return
    if kept[0] and _TITLE_RANK.get(kept[1], 2) >= _TITLE_RANK.get(row[1], 2):
        return
    hidden = conn.execute(_HIDDEN_OF, (owner,)).fetchone()
    conn.execute(_CLEAR_TITLES, (owner, head))
    conn.execute(_SET_SESSION_TITLE, (head, row[0], row[1]))
    bump_session_projection_revision(conn)
    set_views(conn, [head], now, hidden=int(bool(hidden and hidden[0])))


def _hand_off(conn: Any, stamped: str, now: float) -> None:
    """Retire each creation receipt whose current target is a stamped row now carrying another route: the
    conversation's other segments take the target's lane identity, its title moves to the head, and the receipt (with
    its legacy binding) goes. A receipt with a malformed lineage stays."""
    for owner, raw, target in conn.execute(_MOVED, (stamped,)).fetchall():
        lineage = (_decoded(raw) or {}).get("lineage", [owner])
        if not isinstance(lineage, list) or not all(isinstance(sid, str) for sid in lineage):
            continue
        segments = list(dict.fromkeys([owner, *lineage]))
        conn.execute(_LANE, (target, json.dumps(segments), now))
        bump_session_projection_revision(conn)
        _title_follows_head(conn, owner, _segment_root(conn, segments, target), now)
        conn.execute(_DROP_RECEIPT, (owner,))
        conn.execute(_DROP_LEGACY_RECEIPT, (_LEGACY_LOCAL_PREFIX + owner,))


def _binding(row: Any) -> TopicBinding:
    return TopicBinding(*row)


class SQLiteV2RoutingRepository:
    """Routing index, routing peers and Telegram DM topic state of the bound profile's sqlite-v2 store."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    # ── plumbing ──

    def _holder(self) -> Any:
        return self._store.holder()

    def _write(self, fn: Callable[[Any], T]) -> T:
        with translated():
            return self._holder().write(fn, patience_s=WRITE_PATIENCE_S)

    def _read(self, *, snapshot: bool = True) -> ContextManager[Any]:
        """A pooled reader; ``snapshot=False`` for a verb that runs one statement (no BEGIN and ROLLBACK)."""
        return self._holder().read(snapshot=snapshot)

    def _owner(self) -> Optional[str]:
        return own_profile_name(self._store.store_path)

    @staticmethod
    def _retired_params(session_key: str, entry_json: str, now: float) -> dict[str, Any]:
        return {"entry": entry_json, "ns": route_namespace(session_key), "now": now, "horizon": RETRY_HORIZON_S,
                "fence": ROUTE_FENCE_PREFIX}

    # ── routing index ──

    def upsert_routing_entry(self, session_key: str, entry_json: str, *, routing_scope: str = "") -> None:
        if not session_key or not entry_json:
            return
        with translated(), self._read(snapshot=False) as conn:
            current = conn.execute(_CURRENT, (routing_scope, session_key)).fetchone()
        if current is not None and current[0] == entry_json and not self._store.read_only:
            return  # unchanged: no writer lock, no write transaction (ruling V, G9); a read-only handle still refuses
        params = {"scope": routing_scope, "key": session_key,
                  **self._retired_params(session_key, entry_json, time.time())}
        self._write(lambda conn: conn.execute(_UPSERT, params))

    def replace_routing_entries(self, entries: Mapping[str, str], *, routing_scope: str = "") -> set[str]:
        now = time.time()
        routes = [(key, text) for key, text in entries.items() if key and text]
        batches = [json.dumps([{"key": key, "entry": text, "ns": route_namespace(key)}
                               for key, text in routes[start:start + _SAVE_BATCH]])
                   for start in range(0, len(routes), _SAVE_BATCH)]
        keys = json.dumps([key for key, _ in routes])
        judged = {"now": now, "horizon": RETRY_HORIZON_S, "fence": ROUTE_FENCE_PREFIX}

        def write(conn: Any) -> set[str]:
            # Re-judged on every save: a fence landing between two saves drops an unchanged route too.
            retired: list[str] = []
            for wanted in batches:
                retired += json.loads(conn.execute(_RETIRED_MANY, {"wanted": wanted, **judged}).fetchone()[0])
            skip = json.dumps(retired)
            conn.execute(_SAVE_DELETE, {"scope": routing_scope, "keys": keys, "retired": skip})
            for wanted in batches:
                conn.execute(_SAVE_UPSERT, {"scope": routing_scope, "now": now, "wanted": wanted, "retired": skip})
            return set(retired)
        return self._write(write)

    def fence_retired_routes(self, session_ids: Iterable[str], *, namespace: str, expiring: Iterable[str] = ()) -> None:
        ids = sorted({str(sid) for sid in session_ids if sid})
        if not ids:
            return
        sweeping = {str(sid) for sid in expiring}

        def write(conn: Any) -> None:
            now = time.time()
            conn.execute(_RECLAIM, (ROUTE_FENCE_PREFIX, _FENCE_END, now - RETRY_HORIZON_S))
            held = {row[0] for row in conn.execute(_HELD, (json.dumps(ids),)).fetchall()}
            fenced = {sid: {namespace} if sid in held else {namespace, "main"} for sid in ids}
            permanent = json.dumps({"retired_at": now})
            swept = json.dumps({"retired_at": now, "expires": True})
            keys = [(f"{ROUTE_FENCE_PREFIX}{name}:{sid}", sid in sweeping)
                    for sid in ids for name in sorted(fenced[sid])]
            if keep := [(key, permanent) for key, expires in keys if not expires]:
                conn.executemany(_META_SET, keep)
            if ages := [(key, swept) for key, expires in keys if expires]:
                conn.executemany(_FENCE_EXPIRING, ages)
            drop = [(rowid,) for rowid, key, ref in conn.execute(_ROUTES_OF, (json.dumps(ids),)).fetchall()
                    if route_namespace(key) in fenced.get(ref, ())]
            if drop:
                conn.executemany(_DROP_ROUTE, drop)
        self._write(write)

    def sweep_routing_entries_for_sessions(self, session_ids: Iterable[str]) -> int:
        ids = json.dumps(sorted({str(sid) for sid in session_ids if sid}))
        with translated(), self._read(snapshot=False) as conn:
            if not conn.execute(_ROUTED, (ids,)).fetchall():
                return 0
        return int(self._write(lambda conn: conn.execute(_SWEEP, (ids,)).rowcount))

    def route_retired(self, session_key: str, entry_json: str) -> bool:
        with translated(), self._read(snapshot=False) as conn:
            row = conn.execute(_ROUTE_RETIRED, self._retired_params(session_key, entry_json, time.time())).fetchone()
        return bool(row[0])

    def load_routing_entries(self, *, routing_scope: str = "") -> dict[str, str]:
        with translated(), self._read(snapshot=False) as conn:
            return {key: text for key, text in conn.execute(_LOAD, (routing_scope,)).fetchall()}

    def routing_entry_for_session(self, session_id: str) -> Mapping[str, JsonValue] | None:
        if not session_id:
            return None
        with translated(), self._read(snapshot=False) as conn:
            row = conn.execute(_ENTRY_FOR_SESSION, (str(session_id),)).fetchone()
        return _decoded(row[0]) if row is not None else None

    # ── routing peers ──

    def record_session_peer(
        self, session_id: str, *, source: str, user_id: str | None = None, session_key: str | None = None,
        chat_id: str | None = None, chat_type: str | None = None, thread_id: str | None = None,
        display_name: str | None = None, origin_json: str | None = None, include_compression_ancestors: bool = False,
        messaging_lane: bool = False, transport_profile: str | None = None,
    ) -> None:
        if not session_id or not session_key:
            return
        peer = (source, session_key, user_id, chat_id, chat_type, thread_id)
        facets = (display_name, origin_json, transport_profile)
        if include_compression_ancestors:
            self._stamp_chain(str(session_id), peer, facets, messaging_lane)
            return
        with translated(), self._read(snapshot=False) as conn:
            stored = conn.execute(_ORIGIN_READ_RESOLVED, (str(session_id),)).fetchone()
        if stored is not None and tuple(stored[:6]) == peer and all(
                given is None or given == held for given, held in zip(facets, stored[6:])):
            return                                    # the stored stamp already says this: no write transaction

        def write(conn: Any) -> None:
            now = time.time()
            target = resolve_session_id(conn, str(session_id))
            if target is not None and conn.execute(_STAMP, (target, *peer, *facets, now)).rowcount:
                bump_session_projection_revision(conn)
                return
            if target is None:
                # A missing row is inserted with the full identity, beside any retirement of the id.
                target = str(session_id)
                conn.execute(_PRINCIPAL, (LOCAL_PRINCIPAL, now))
                conn.execute(_INSERT_SESSION, (target, LOCAL_PRINCIPAL, source, now, None))
            origin = {"source": source, "created_source": source, "user_id": user_id, "session_key": session_key,
                      "chat_id": chat_id, "chat_type": chat_type, "thread_id": thread_id,
                      "display_name": display_name, "origin_text": origin_json,
                      "transport_profile": transport_profile, "profile_name": self._owner()}
            conn.execute(_INSERT_ORIGIN, (target, *(origin[key] for key in _ORIGIN), now))
            bump_session_projection_revision(conn)
        self._write(write)

    def _stamp_chain(self, session_id: str, peer: tuple[Any, ...], facets: tuple[Any, ...], lane: bool) -> None:
        """Stamp the row and its compression ancestors (never inserting one); with ``lane``, hand the local
        conversations whose current target the stamp moved off to that messaging lane, in the same write."""
        def write(conn: Any) -> None:
            sid = resolve_session_id(conn, session_id)
            if sid is None:
                return
            chain = json.dumps([row[0] for row in conn.execute(_COMPRESSION_ANCESTORS, (sid,)).fetchall()])
            now = time.time()
            conn.execute(_STAMP_MANY, (chain, *peer, *facets, now))
            bump_session_projection_revision(conn)
            if lane:
                _hand_off(conn, chain, now)
        self._write(write)

    def adopt_orphan(self, orphan_id: str, donor_id: str) -> bool:
        if not orphan_id or not donor_id or orphan_id == donor_id:
            return False
        owner = self._owner()

        def write(conn: Any) -> bool:
            donor = conn.execute(_ADOPT_READ, (donor_id,)).fetchone()
            orphan = conn.execute(_ADOPT_READ, (orphan_id,)).fetchone()
            if donor is None or orphan is None or not donor[0] or orphan[0] or (donor[7] or "") != (orphan[7] or ""):
                return False
            if owner is not None and (donor[8] or owner) != (orphan[8] or owner):
                return False
            now = time.time()
            conn.execute(_ADOPT_STAMP, (orphan_id, *donor[:7], now))
            conn.execute(_ADOPT_LINK, (orphan_id, donor_id, now))
            # Retired under a reason recovery never resumes, so the orphan keeps the chat.
            conn.execute(_ADOPT_RETIRE, (donor_id, now, END_REASON_SUPERSEDED_BY_REPAIR))
            bump_session_projection_revision(conn)
            return True
        return bool(self._write(write))

    # ── peer recovery ──

    def latest_session_for_peer(
        self, *, source: str, user_id: str | None = None, session_key: str | None = None,
        chat_id: str | None = None, chat_type: str | None = None, thread_id: str | None = None,
    ) -> RecoveredPeerSession | None:
        if not session_key:
            return None
        holder = self._holder()
        with translated(), self._read() as conn:
            found = conn.execute(_PEER_BY_KEY, (session_key, source)).fetchone()
            has_messages = bool(found[1]) if found is not None else True
            if found is None and chat_id is not None and chat_type is not None:
                statement = _PEER_BY_CHAT if chat_id else _PEER_BY_NO_CHAT
                found = conn.execute(statement, {"source": source, "chat": chat_id, "user": user_id,
                                                 "chat_type": chat_type, "thread": thread_id,
                                                 "owner": self._owner()}).fetchone()
            rows = read_rows(conn, [found[0]]) if found is not None else []
        if not rows:
            return None
        record = build_record(rows[0], loader=totals_loader(holder, rows[0]))
        return RecoveredPeerSession(session=record, has_messages=has_messages)

    def session_for_origin(
        self, *, platform: str, chat_id: str, thread_id: str | None = None, user_id: str | None = None,
    ) -> str | None:
        if not platform or chat_id in (None, ""):
            return None
        thread = None if thread_id is None else str(thread_id)
        with translated(), self._read(snapshot=False) as conn:
            rows = conn.execute(_FOR_ORIGIN, (platform, str(chat_id), thread)).fetchall()
        if not rows:
            return None
        if user_id:
            exact = [sid for sid, user in rows if str(user or "") == str(user_id)]
            if exact:
                return str(exact[0])
            if len(rows) > 1:
                return None
        elif len({u for u in (str(user or "").strip() for _sid, user in rows) if u}) > 1:
            return None
        return str(rows[0][0])

    # ── orphans ──

    def orphaned_sessions(self, *, max_gap_s: float | None = None) -> tuple[OrphanReport, ...]:
        gap = ORPHAN_ADOPTION_MAX_GAP_S if max_gap_s is None else float(max_gap_s)
        owner = self._owner()
        with translated(), self._read() as conn:
            orphans = conn.execute(_ORPHANS).fetchall()
            batch = json.dumps([[sid, parent, src, user, started, last, profile or owner]
                                for sid, src, user, started, parent, profile, last, _count in orphans])
            donors = ({row[0]: row[1:] for row in conn.execute(_DONORS, (batch, owner, gap)).fetchall()}
                      if orphans else {})
        records: list[dict[str, Any]] = []
        for sid, src, _user, started, parent, _profile, last, count in orphans:
            lineage, contiguous = donors.get(sid, (None, None))
            donor: Optional[list[Any]] = None
            reason = ""
            if parent:
                evidence = "lineage"
                donor = json.loads(lineage) if lineage else None
                if donor is None:
                    reason = "parent session carries no gateway identity of this source"
            else:
                evidence = "contiguity"
                candidates = json.loads(contiguous) if contiguous else []
                if not candidates:
                    reason = f"no keyed predecessor fell quiet within {gap:.0f}s of this session's start"
                elif len(candidates) > 1:
                    reason = "ambiguous: more than one keyed predecessor matches this window"
                else:
                    donor = candidates[0]
            records.append({
                "orphan_id": SessionId(sid), "source": src, "message_count": int(count),
                "started_at": started, "last_active": last,
                "donor_id": SessionId(donor[0]) if donor else None, "session_key": donor[1] if donor else None,
                "evidence": evidence if donor else "", "adoptable": donor is not None, "reason": reason})
        # Two unkeyed successors claiming one predecessor: at most one continues that chat.
        claims: dict[Any, int] = {}
        for record in records:
            if record["adoptable"]:
                claims[record["donor_id"]] = claims.get(record["donor_id"], 0) + 1
        for record in records:
            if claims.get(record["donor_id"], 0) > 1:
                record["adoptable"] = False
                record["reason"] = "ambiguous: more than one unkeyed session claims this predecessor"
        return tuple(OrphanReport(**record) for record in records)

    # ── never-active rows ──

    def never_active_keyed_sessions(self, *, older_than_days: float) -> tuple[NeverActiveSession, ...]:
        if older_than_days < 0:
            raise ValueError(
                f"older_than_days must be >= 0, got {older_than_days!r}: a negative "
                "retention builds a future cutoff that matches every never-active keyed row.")
        cutoff = time.time() - float(older_than_days) * 86400.0
        with translated(), self._read(snapshot=False) as conn:
            rows = conn.execute(_NEVER_ACTIVE, (cutoff,)).fetchall()
        return tuple(NeverActiveSession(SessionId(sid), key, src, chat, chat_type, user, started)
                     for sid, key, src, chat, chat_type, user, started in rows)

    def prune_never_active(self, *, older_than_days: float, artifacts: SessionArtifacts | None = None,
                           media_root: str) -> NeverActivePrune:
        candidates = self.never_active_keyed_sessions(older_than_days=older_than_days)
        wanted = json.dumps([str(row.session_id) for row in candidates])
        with translated(), self._read() as conn:
            # A local reset tip is its conversation's current target, not a never-active chat: the conversation
            # holds the earlier segments' history and the owner's queued work.
            ids = {sid for sid, own, chat, chat_receipt in conn.execute(_LOCAL_RECEIPTS, (wanted,)).fetchall()
                   if _local_conversation(sid, own, chat, chat_receipt) == {sid}}
            if not ids:
                return NeverActivePrune(0, 0, 0, (), ())
            # The delete drops the deleted rows' routes in its own transaction: count what named a candidate before
            # it commits; the caller's sweep catches what a concurrent writer re-added.
            routed = [row[0] for row in conn.execute(_PRUNE_ROUTED, (json.dumps(sorted(ids)),)).fetchall()]
        sessions = cast(Any, self._store).sessions            # a repository the store sets by its registered name
        outcome = sessions.delete_many([SessionId(sid) for sid in sorted(ids)], skip_guarded=True,
                                       media_root=media_root)
        if artifacts is not None:
            artifacts.remove_for(outcome.removed_ids)
        kept = {str(sid) for sid in outcome.skipped_guarded}
        return NeverActivePrune(
            outcome.deleted, sum(1 for sid in routed if sid not in kept), len(kept),
            tuple(SessionId(sid) for sid in sorted(ids - kept)), tuple(sorted(outcome.removed_ids)))

    # ── Telegram DM topics ──

    def prepare_topic_storage(self) -> None:
        with translated(), self._read(snapshot=False) as conn:
            row = conn.execute(_META_GET, (TOPIC_SCHEMA_META_KEY,)).fetchone()
        if row is not None and row[0] == "3":
            return                                    # the tables exist from creation; the version is recorded
        self._write(lambda conn: conn.execute(_META_SET, (TOPIC_SCHEMA_META_KEY, "3")))

    def enable_topic_mode(self, *, chat_id: str, user_id: str, profile_name: str = "default",
                          has_topics_enabled: bool | None = None,
                          allows_users_to_create_topics: bool | None = None) -> None:
        self.prepare_topic_storage()

        def flag(value: Optional[bool]) -> Optional[int]:
            return None if value is None else int(bool(value))
        params = (normalize_topic_profile_name(profile_name), str(chat_id), str(user_id), time.time(),
                  flag(has_topics_enabled), flag(allows_users_to_create_topics))
        self._write(lambda conn: conn.execute(_MODE_UPSERT, params))

    def disable_topic_mode(self, *, chat_id: str, profile_name: str = "default", clear_bindings: bool = True) -> None:
        profile, chat = normalize_topic_profile_name(profile_name), str(chat_id)

        def write(conn: Any) -> None:
            conn.execute(_MODE_OFF, (profile, chat, time.time()))
            if clear_bindings:
                conn.execute(_CLEAR_CHAT, (profile, chat))
        self._write(write)

    def delete_topic_binding(self, *, chat_id: str, thread_id: str, profile_name: str = "default") -> int:
        profile, chat, thread = normalize_topic_profile_name(profile_name), str(chat_id), str(thread_id)

        def write(conn: Any) -> int:
            deleted = conn.execute(_DELETE_BINDING, (profile, chat, thread)).rowcount or 0
            # The chat's last binding of this profile gone: its mode goes off in the same write.
            if deleted and conn.execute(_CHAT_HAS_BINDING, (profile, chat)).fetchone() is None:
                conn.execute(_MODE_OFF, (profile, chat, time.time()))
            return deleted
        return int(self._write(write))

    def bind_topic(
        self, *, chat_id: str, thread_id: str, user_id: str, session_key: str, session_id: str,
        managed_mode: str = "auto", profile_name: str = "default", expected_session_id: str | None = None,
        move_session: bool = False,
    ) -> bool:
        self.prepare_topic_storage()
        profile, chat, thread = normalize_topic_profile_name(profile_name), str(chat_id), str(thread_id)
        sid = str(session_id)

        def write(conn: Any) -> bool:
            if expected_session_id is not None:
                current = conn.execute(_BOUND_TO, (profile, chat, thread)).fetchone()
                if current is None or str(current[0]) != str(expected_session_id):
                    return False
            linked = conn.execute(_SESSION_LINK_OF, (sid,)).fetchone()
            if linked is not None and tuple(map(str, linked)) != (profile, chat, thread):
                if not move_session or str(linked[0]) != profile:          # never across profiles
                    raise TopicAlreadyLinked(sid)
                conn.execute(_UNLINK_SESSION, (sid,))
            owner = resolve_session_id(conn, sid)
            if owner is None:
                raise SessionRowMissing(SessionId(sid))
            conn.execute(_BIND, (profile, chat, thread, str(user_id), str(session_key), owner, managed_mode,
                                 time.time()))
            return True
        return bool(self._write(write))

    def is_topic_mode_enabled(self, *, chat_id: str, user_id: str, profile_name: str = "default") -> bool:
        params = (normalize_topic_profile_name(profile_name), str(chat_id), str(user_id))
        with translated(), self._read(snapshot=False) as conn:
            row = conn.execute(_MODE_ENABLED, params).fetchone()
        return bool(row[0]) if row is not None else False

    def get_topic_binding(self, *, chat_id: str, thread_id: str, profile_name: str = "default") -> TopicBinding | None:
        params = (normalize_topic_profile_name(profile_name), str(chat_id), str(thread_id))
        with translated(), self._read(snapshot=False) as conn:
            row = conn.execute(_BINDING, params).fetchone()
        return _binding(row) if row is not None else None

    def list_topic_bindings_for_chat(self, *, chat_id: str, profile_name: str = "default") -> tuple[TopicBinding, ...]:
        params = (normalize_topic_profile_name(profile_name), str(chat_id))
        with translated(), self._read(snapshot=False) as conn:
            return tuple(_binding(row) for row in conn.execute(_CHAT_BINDINGS, params).fetchall())

    def get_topic_binding_for_session(self, *, session_id: str) -> TopicBinding | None:
        with translated(), self._read(snapshot=False) as conn:
            row = conn.execute(_SESSION_BINDING, (str(session_id),)).fetchone()
        return _binding(row) if row is not None else None

    def is_session_linked_to_topic(self, *, session_id: str) -> bool:
        with translated(), self._read(snapshot=False) as conn:
            return bool(conn.execute(_SESSION_LINKED, (str(session_id),)).fetchone()[0])


register_repository("routing", SQLiteV2RoutingRepository)
