"""The shared delete engine of the sqlite-v2 provider.

Every delete verb runs ``execute_delete_in_txn`` inside a state.db write transaction its caller already opened (the
fenced runtime ``Delete``, ``delete``, ``delete_many``, ``delete_if_empty``, ``delete_empty``, the prunes and the
never-active sweep) and queues ``post_commit_purge`` to run after that transaction committed. The engine never
begins, commits or rolls back.

A delete is set based: the requested roots and, by mode, their local conversation, compression chain and recursive
delegation closure (``links.kind IN ('delegation', 'continuation')`` up to ``MAX_DEPTH``, following every delegation
edge and a continuation edge only when the continued session's newest prefix still carries ``$._delegate_from`` in
``model_config_json``, so a compressed sub-agent continuation goes with its chat while a conversation a person
continued stays) land in TEMP ``_del_*`` tables, and every state write is one statement keyed by those tables, so a
delete's statement count is the same for one session as for fifty. Every join out of a TEMP table is a ``CROSS JOIN``
(the planner holds no statistics for TEMP tables and would otherwise drive from the big table), and every lease probe
reads ``+l.expires_at`` so the primary key, not ``leases_expires``, serves it.

The victim pass, in one transaction: the victims' presenting entries (their ``messages.id``, the search docids, in-flight
unfed rows included) are collected; the media their admissions hold and the archives their rows point at become
retirement candidates; turns and runs are retired to tombstone receipts (payloads and transcript copies dropped, digests
kept) and the mutation receipts lose the text they quote; the log, ledgers and controller rows are deleted child before
parent, then the prefixes, system prompts and tool lists no session names any more; each deleted id gets its retirement
fence (expiring for a housekeeping sweep's, unless the id was generated); surviving children are detached (their link
keeps its kind and loses its parent); the session rows go last, taking the rest by the schema's cascades.

After the commit, ``post_commit_purge`` drops the victims' ``session_rollup`` rows and queues their docids (fed docs by
``search_doc_session`` plus the docids collected in the transaction) into ``search_purge``. It never deletes a
``search_doc`` row: the search drain reads ``search_doc.flags`` to remove the postings and record the BM25 debt in the
same transaction that removes the doc.

A requested id names a session row or nothing. Lease guards read the session's own id and its conversation's.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Literal, Mapping, Optional, Sequence

from persistence.conversation.sessions import PROVIDER_OUTAGE_PREFIX
from persistence.housekeeping.maintenance import STALE_OPEN_EMPTY_MIN_AGE, STALE_OPEN_EMPTY_SOURCES
from session_rules.media import (
    ARCHIVE_POINTER_MARKERS, admission_media_references, hosted_document_references, retirement_candidates_in_text,
)

from .. import sql_registry
from .._holder import register_open_hook
from ..authority._admissions_rows import encode_result, load_result
from ..authority._shared import CONVERSATION_KEY_REASON, conversation_key_of
from ..conversation._payloads import fetch_bodies
from ..conversation._session_graph import Graph, newest_prefix, voice_chat_sql
from ..conversation._session_listing import _local_lineages
from ..ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text

__all__ = [
    "DELETE_MODES", "DeleteMode", "DeleteTxnResult", "compact_result", "execute_delete_in_txn", "leased",
    "local_conversations", "post_commit_purge", "retire_selected", "whole_conversations",
]

logger = logging.getLogger("hermes_state")

DeleteMode = Literal["closure", "discard", "if_empty", "empty", "stale_open", "never_active"]
DELETE_MODES: tuple[str, ...] = ("closure", "discard", "if_empty", "empty", "stale_open", "never_active")

#: How deep the delegation closure walks (``UNION`` drops a repeat first; a cycle stops at the cap).
MAX_DEPTH = 64

_MSG = "('message','observation','compaction')"
_TRANSCRIPT_RESULT_FIELDS = ("messages", "last_reasoning", "tools", "_turn_user_row")
#: The members of a mutation receipt's result that quote the conversation.
_TRANSCRIPT_MUTATION_FIELDS = ("target_message", "summary", "title")
_TEMP_REASON = "drives the victim set (a TEMP _del_* table, O(victims) by construction); every probe from it is an index seek"


@dataclass(frozen=True, slots=True)
class DeleteTxnResult:
    """What one delete transaction did: ``deleted`` session ids, ``guarded`` roots skipped or refused for a live lease
    or live ledger work, ``pinned`` roots spared or refused for a pin, ``refusal`` the reason code when the whole call
    refused (nothing deleted), ``docids`` the victims' ``messages.id`` values collected inside the transaction (for the
    post-commit purge queue), ``media_paths`` files the deleted sessions named, for the caller to release."""

    mode: str
    deleted: tuple[str, ...] = ()
    guarded: tuple[str, ...] = ()
    pinned: tuple[str, ...] = ()
    refusal: Optional[str] = None
    docids: tuple[int, ...] = ()
    media_paths: tuple[str, ...] = ()


def _q(name: str, sql: str, *, reason: Optional[str] = None, expect: Optional[str] = None) -> str:
    return sql_registry.declare(f"delete.{name}", "maintenance", sql, reason=reason, expect=expect)


# ------------------------------------------------------------------ the TEMP tables

_TEMP = (
    _q("temp.closure", """CREATE TEMP TABLE IF NOT EXISTS _del_closure(root TEXT NOT NULL, session_id TEXT NOT NULL,
    depth INTEGER NOT NULL, PRIMARY KEY (root, session_id)) WITHOUT ROWID"""),
    _q("temp.victims", "CREATE TEMP TABLE IF NOT EXISTS _del_victims(session_id TEXT PRIMARY KEY) WITHOUT ROWID"),
    _q("temp.ids", """CREATE TEMP TABLE IF NOT EXISTS _del_ids(id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
    kind TEXT NOT NULL, first_seq INTEGER NOT NULL) WITHOUT ROWID"""),
)
_CLEAR = (
    _q("clear.closure", "DELETE FROM temp._del_closure"),
    _q("clear.victims", "DELETE FROM temp._del_victims"),
    _q("clear.ids", "DELETE FROM temp._del_ids"),
)

# ------------------------------------------------------------------ request resolution and the closure

_RESOLVE = _q("resolve", """SELECT j.value, s.id FROM json_each(?1) j
    LEFT JOIN sessions s ON s.id = j.value""",
    reason="one row per requested id (the caller's JSON array); each a primary-key seek of sessions",
    expect="SCAN j")
_SEED = _q("seed", "INSERT OR IGNORE INTO _del_closure(root, session_id, depth) VALUES (?1, ?2, 0)")
_CLOSURE = _q("closure", f"""INSERT OR IGNORE INTO _del_closure(root, session_id, depth)
    WITH RECURSIVE c(root, sid, depth) AS (
        SELECT root, session_id, 0 FROM _del_closure
        UNION
        SELECT c.root, k.session_id, c.depth + 1 FROM c CROSS JOIN links k
        WHERE k.from_session_id = c.sid AND k.kind IN ('delegation', 'continuation') AND c.depth < {MAX_DEPTH}
          AND (k.kind = 'delegation' OR EXISTS (  -- a compressed sub-agent's next session carries the marker too
              SELECT 1 FROM prefixes x WHERE x.sha256 = {newest_prefix('k.session_id', 'dm')}
                AND json_valid(x.model_config_json)
                AND json_extract(x.model_config_json, '$._delegate_from') IS NOT NULL)))
    SELECT root, sid, MIN(depth) FROM c GROUP BY root, sid""",
    reason=_TEMP_REASON + "; the recursive walk seeks links_from per frontier row and its GROUP BY sorts closure rows "
                          "only", expect="links_from (from_session_id=? AND kind=?)")


def leased(session: str, now: str, resource: Optional[str] = None) -> str:
    """SQL: a live lease (of ``resource``, or any) on the session ``session`` names. A turn leases its conversation (the
    root of the compression chain), so a turn lease there counts too, unless compression closed the session: the
    turn runs on its live successor."""
    of = f" AND l.resource = '{resource}'" if resource else ""
    live = f"AND l.holder IS NOT NULL AND +l.expires_at > {now}"
    own = f"EXISTS (SELECT 1 FROM leases l WHERE l.session_id = {session}{of} {live})"
    if resource == "compaction":
        return f"({own})"
    return f"""({own} OR (
        EXISTS (SELECT 1 FROM leases l WHERE l.session_id = {conversation_key_of(session)} AND l.resource = 'turn' {live})
        AND NOT EXISTS (SELECT 1 FROM sessions z WHERE z.id = {session} AND z.end_reason = 'compression')))"""


_TURN_LIVE = "EXISTS (SELECT 1 FROM turns t WHERE t.session_id = c.session_id AND t.status {test})"
_RUN_LIVE = "EXISTS (SELECT 1 FROM runs r WHERE r.session_id = c.session_id AND r.status {test})"
_PINNED = """EXISTS (SELECT 1 FROM sessions s CROSS JOIN session_views v
    ON v.session_id = s.id AND v.principal_id = s.owner_principal_id WHERE s.id = c.session_id AND v.pinned = 1)"""
_GUARDS = _q("guards", f"""SELECT c.root,
        MAX({leased("c.session_id", "?1")}),
        MAX({_TURN_LIVE.format(test="= 'unknown'")} OR {_RUN_LIVE.format(test="= 'unknown'")}),
        MAX({_TURN_LIVE.format(test="!= 'terminal'")} OR {_RUN_LIVE.format(test="!= 'terminal'")}),
        MAX(c.depth = 0 AND {_PINNED})
    FROM _del_closure c GROUP BY c.root""",
    reason=_TEMP_REASON, expect="SCAN c")
_DROP_ROOTS = _q("drop_roots", "DELETE FROM _del_closure WHERE root IN (SELECT value FROM json_each(?1))",
                  reason="the kept roots (a JSON array, at most the requested ones)", expect="SCAN json_each")
_CLOSURE_ROWS = _q("closure.rows", "SELECT root, session_id, depth FROM _del_closure",
                   reason=_TEMP_REASON, expect="SCAN _del_closure")
_VICTIMS_FROM_CLOSURE = _q("victims.closure",
                           "INSERT OR IGNORE INTO _del_victims(session_id) SELECT session_id FROM _del_closure",
                           reason=_TEMP_REASON, expect="SCAN _del_closure")
_VICTIMS_FROM_JSON = _q("victims.json", """INSERT OR IGNORE INTO _del_victims(session_id)
    SELECT s.id FROM json_each(?1) j CROSS JOIN sessions s ON s.id = j.value""",
    reason="the caller's selected ids (a JSON array); each a primary-key seek", expect="SCAN j")

# ------------------------------------------------------------------ the sweep selections

_EMPTY_SELECT = _q("empty.select", f"""INSERT OR IGNORE INTO _del_victims(session_id)
    SELECT s.id FROM sessions s
    WHERE s.ended_at IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM session_views v WHERE v.session_id = s.id AND v.principal_id = s.owner_principal_id
                      AND (v.archived IS NOT NULL OR v.pinned = 1))
      AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})
      AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.status != 'terminal')
      AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.id AND r.status != 'terminal')
      AND NOT {voice_chat_sql('s.id')}""",
    reason="the delete-empty sweep: one pass over sessions (O(sessions), never O(messages)); each probe is an index "
           "seek", expect="SCAN s")
_STALE_SELECT = _q("stale.select", f"""SELECT s.id FROM sessions s INDEXED BY sessions_open
    CROSS JOIN session_origins o ON o.session_id = s.id
    WHERE s.ended_at IS NULL AND s.created_at < ?2 AND o.source IN (SELECT value FROM json_each(?1)) AND s.title IS NULL
      AND COALESCE((SELECT r.activity_at FROM session_runtime r WHERE r.session_id = s.id), s.created_at) < ?2
      AND NOT EXISTS (SELECT 1 FROM session_views v WHERE v.session_id = s.id AND v.principal_id = s.owner_principal_id
                      AND v.pinned = 1)
      AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG})
      AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.status != 'terminal')
      AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.id AND r.status != 'terminal')
      AND NOT {leased("s.id", "?3")}""",
    reason="the stale open-empty sweep: the open rows started before the cutoff (the sessions_open range), each a "
           "primary-key seek of its origin", expect="sessions_open")
# The victims whose compression ancestry (continuation links into compression-ended parents) reaches a pinned row.
_PINNED_TAIL = _q("pinned_tail", """WITH RECURSIVE up(victim, sid, depth) AS (
        SELECT session_id, session_id, 0 FROM _del_victims
        UNION
        SELECT up.victim, k.from_session_id, up.depth + 1 FROM up
        CROSS JOIN links k ON k.session_id = up.sid
        CROSS JOIN sessions p ON p.id = k.from_session_id
        WHERE k.kind = 'continuation' AND p.end_reason = 'compression' AND up.depth < 1000)
    SELECT DISTINCT up.victim FROM up CROSS JOIN sessions s ON s.id = up.sid
    CROSS JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id
    WHERE up.depth > 0 AND v.pinned = 1""",
    reason=_TEMP_REASON + "; the upward walk is a primary-key seek of links and sessions per step", expect="SCAN up")
_DROP_VICTIMS = _q("drop_victims", "DELETE FROM _del_victims WHERE session_id IN (SELECT value FROM json_each(?1))",
                    reason="the spared victims (a JSON array, at most the selected ones)", expect="SCAN json_each")
_VICTIM_ROWS = _q("victims.rows", "SELECT session_id FROM _del_victims", reason=_TEMP_REASON,
                  expect="SCAN _del_victims")

# ------------------------------------------------------------------ the victim pass

_IDS = _q("ids", """INSERT OR IGNORE INTO _del_ids(id, session_id, kind, first_seq)
    SELECT session_id, session_id, 'session', 0 FROM _del_victims""", reason=_TEMP_REASON, expect="SCAN _del_victims")
_ID_ROWS = _q("ids.rows", "SELECT id, session_id, kind, first_seq FROM _del_ids", reason=_TEMP_REASON,
              expect="SCAN _del_ids")
_DOCS = _q("docs", f"""SELECT m.id FROM _del_victims CROSS JOIN messages m ON m.session_id = _del_victims.session_id
    WHERE m.kind IN {_MSG}""", reason=_TEMP_REASON, expect="SCAN _del_victims")
_TURN_ROWS = _q("turns.rows", """SELECT t.id, t.session_id, t.principal_id, t.request_id, t.payload_digest,
        t.payload_json, t.result_text, t.result_sha256, t.status, t.outcome, t.intent, t.ordinal, t.admitted_at,
        t.settled_at, t.owner_epoch, t.generation
    FROM _del_victims CROSS JOIN turns t ON t.session_id = _del_victims.session_id""",
    reason=_TEMP_REASON, expect="SCAN _del_victims")
_MARKER_TEST = " OR ".join(f"instr(p.body, '{marker}') > 0" for marker in ARCHIVE_POINTER_MARKERS)
_ARCHIVE_PARTS = _q("archive_parts", f"""SELECT p.body FROM _del_victims
    CROSS JOIN messages m ON m.session_id = _del_victims.session_id
    CROSS JOIN parts p ON p.message_id = m.id
    WHERE p.body IS NOT NULL AND ({_MARKER_TEST})""",
    reason=_TEMP_REASON + "; the victims' parts by the (message_id, ordinal) key, only the rows naming an archive leave "
                          "the engine", expect="SCAN _del_victims")
_RETIRE_MEDIA = _q("retire.media", f"""INSERT OR IGNORE INTO receipts(key, kind, session_id, result_json, created_at,
        {', '.join(RECEIPT_TYPED)})
    VALUES ('retired_media:' || ?1, 'retired_media', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)""")
_RETIRE_SPILLOVER = _q("retire.spillover", f"""INSERT OR IGNORE INTO receipts(key, kind, result_json, created_at,
        {', '.join(RECEIPT_TYPED)})
    VALUES ('retired_spillover:' || ?1, 'retired_spillover', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)""")
_TOMB_TURN = _q("tomb.turn", f"""INSERT OR REPLACE INTO receipts(key, kind, principal_id, session_id, request_id, digest,
        result_json, created_at, {', '.join(RECEIPT_TYPED)})
    VALUES ('turn_tombstone:' || ?1, 'turn_tombstone', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)""")
# The run tombstone's body is built here; of the typed columns only r_status has a member in it (its run's status).
_TOMB_RUNS = _q("tomb.runs", """INSERT INTO receipts(key, kind, session_id, digest, result_json, created_at, r_status)
    SELECT 'run_tombstone:' || r.id, 'run_tombstone', r.session_id, r.adoption_digest,
        json_object('id', r.id, 'kind', r.kind, 'status', r.status, 'generation', r.generation,
                    'last_sequence', r.last_sequence, 'stop_cause', r.stop_cause, 'created_at', r.created_at,
                    'ended_at', r.ended_at, 'retired_at', ?1,
                    'receipts', (SELECT json_group_array(json_object('sequence', rr.sequence,
                                                                     'payload_digest', rr.payload_digest))
                                 FROM run_receipts rr WHERE rr.run_id = r.id)),
        ?1, r.status
    FROM _del_victims CROSS JOIN runs r ON r.session_id = _del_victims.session_id""",
    reason=_TEMP_REASON, expect="SCAN _del_victims")
_RUN_RECEIPTS = _q("run_receipts", """DELETE FROM run_receipts WHERE run_id IN
    (SELECT r.id FROM _del_victims CROSS JOIN runs r ON r.session_id = _del_victims.session_id)""",
    reason=_TEMP_REASON, expect="SCAN _del_victims")
_RUNS = _q("runs", "DELETE FROM runs WHERE session_id IN (SELECT session_id FROM _del_victims)")
_DELIVERIES = _q("deliveries", """DELETE FROM deliveries WHERE turn_id IN
    (SELECT t.id FROM _del_victims CROSS JOIN turns t ON t.session_id = _del_victims.session_id)""",
    reason=_TEMP_REASON, expect="SCAN _del_victims")
_USAGE = _q("usage", "DELETE FROM usage WHERE session_id IN (SELECT session_id FROM _del_victims)")
_MESSAGES = _q("messages", "DELETE FROM messages WHERE session_id IN (SELECT session_id FROM _del_victims)")
# The prefixes the victims name (prompt, tools, folder), read before their entries go; after, each that no entry names
# any more is deleted, then each of its two bodies that no prefix names (a system prompt can quote the user: memory,
# project files).
_PREFIXES_NAMED = _q("prefixes.named", """SELECT DISTINCT x.sha256, x.system_prompt_sha256, x.tools_sha256
    FROM _del_victims CROSS JOIN messages m INDEXED BY messages_edits ON m.session_id = _del_victims.session_id
    CROSS JOIN prefixes x ON x.sha256 = m.prefix_sha256 WHERE m.kind != 'message' AND m.kind = 'prefix'""",
    reason=_TEMP_REASON + "; the DISTINCT holds the victims' prefixes only", expect="SCAN _del_victims")
_PREFIXES = _q("prefixes", """DELETE FROM prefixes WHERE sha256 IN (SELECT value FROM json_each(?1))
    AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.prefix_sha256 = prefixes.sha256)""",
    reason="the victims' prefixes (a JSON array), each a primary-key seek and a messages_prefix_sha probe",
    expect="messages_prefix_sha")
_PREFIX_PROMPTS = _q("prefix_prompts", """DELETE FROM prefix_prompts WHERE sha256 IN (SELECT value FROM json_each(?1))
    AND NOT EXISTS (SELECT 1 FROM prefixes x WHERE x.system_prompt_sha256 = prefix_prompts.sha256)""",
    reason="the victims' prompts (a JSON array), each a primary-key seek and a prefixes_prompt probe",
    expect="prefixes_prompt")
_PREFIX_TOOLS = _q("prefix_tools", """DELETE FROM prefix_tools WHERE sha256 IN (SELECT value FROM json_each(?1))
    AND NOT EXISTS (SELECT 1 FROM prefixes x WHERE x.tools_sha256 = prefix_tools.sha256)""",
    reason="the victims' tools texts (a JSON array), each a primary-key seek and a prefixes_tools probe",
    expect="SCAN json_each")
_TURNS = _q("turns", "DELETE FROM turns WHERE session_id IN (SELECT session_id FROM _del_victims)")
# The mutation receipts naming a victim, as requested or in their result (a rewind of an older release's chain names the
# segment it took the message from).
_MUTATIONS = _q("mutations", """SELECT r.key, r.result_json FROM receipts r INDEXED BY receipts_mutation_ops
    WHERE r.kind = 'mutation' AND EXISTS (SELECT 1 FROM _del_victims v WHERE v.session_id IN (r.session_id, r.r_session_id,
        json_extract(r.result_json, '$.target_message.session_id'), json_extract(r.result_json, '$.target_session_id'),
        json_extract(r.result_json, '$.previous_target_session_id')))""",
    reason="one pass over the mutation receipts (their partial index, one per rewind, rename or other command)",
    expect="receipts_mutation_ops")
_REDACT_MUTATION = _q("mutation.redact", f"""UPDATE receipts SET result_json = ?2,
        {', '.join(f"{column} = ?{n}" for n, column in enumerate(RECEIPT_TYPED, 3))}
    WHERE key = ?1 AND kind = 'mutation'""")
_SUB_RUNTIME = _q("subscription_runtime", """DELETE FROM subscription_runtime WHERE subscription_id IN
    (SELECT s.id FROM _del_victims CROSS JOIN subscriptions s ON s.session_id = _del_victims.session_id)""",
    reason=_TEMP_REASON, expect="SCAN _del_victims")
_ROUTES = _q("routes", "DELETE FROM routes WHERE session_ref IN (SELECT id FROM _del_ids)")
_RUNTIME = _q("session_runtime", "DELETE FROM session_runtime WHERE session_id IN (SELECT id FROM _del_ids)")
# A creation receipt goes with its conversation: when its id is deleted and so is the conversation's current target (a
# pruned reset ancestor whose conversation lives on in a child keeps it).
_CREATE_RECEIPTS = _q("create_receipts", """DELETE FROM receipts
    WHERE key IN (SELECT 'create:' || session_id FROM _del_victims) AND kind = 'create'
      AND COALESCE(json_extract(r_lineage, '$[#-1]'), session_id)
          IN (SELECT session_id FROM _del_victims)""",
    reason=_TEMP_REASON, expect="SCAN _del_victims")
_API_RECEIPTS = _q("api_receipts", """DELETE FROM receipts
    WHERE session_id IN (SELECT session_id FROM _del_victims) AND kind IN ('bind', 'declared_key')""")
# The victims with a generated id, by the rules of the current store (``_local_conversations``, ``_DERIVED_API_SQL``):
# every id of a Bot Chat or agent-to-agent conversation, read from its creation receipt; a hosted-room member; an API
# session no caller named.
_GENERATED = _q("generated", f"""SELECT v.session_id FROM _del_victims v
        CROSS JOIN session_origins o ON o.session_id = v.session_id
        WHERE o.source = 'bot_room' OR (o.source = 'api_server' AND v.session_id GLOB 'api-{'[0-9a-f]' * 16}')
    UNION
    SELECT v.session_id FROM receipts r
        CROSS JOIN json_each(json_insert(COALESCE(r.r_lineage, '[]'), '$[#]', r.r_session_id, '$[#]', r.r_target)) j
        CROSS JOIN _del_victims v ON v.session_id = j.value
        WHERE r.key >= 'create:' AND r.key < 'create;' AND r.kind = 'create'
          AND (COALESCE(r.request_id, json_extract(r.result_json, '$.request_id')) GLOB 'bot-chat:*'
               OR COALESCE(r.request_id, json_extract(r.result_json, '$.request_id')) GLOB 'a2a:*')""",
    reason=_TEMP_REASON + "; the creation receipts' key range (one per local conversation), as every local lineage read",
    expect="SCAN v")
_DETACH = _q("detach", """UPDATE links SET from_session_id = NULL
    WHERE from_session_id IN (SELECT session_id FROM _del_victims)
      AND session_id NOT IN (SELECT session_id FROM _del_victims)""")
_RETIRED = _q("retired", """INSERT OR REPLACE INTO receipts(key, kind, session_id, expiring, created_at)
    SELECT 'retired_session:' || id, 'retired_session', id, ?2 AND id NOT IN (SELECT value FROM json_each(?3)), ?1
    FROM _del_ids""",
    reason=_TEMP_REASON, expect="SCAN _del_ids")
# A deleted chat's per-session state_meta keys (its open prompts, persistent turn and queue hold) and its provider-
# outage records, one per route: the route digest holds no ':', so a key with one after '<prefix><sid>:' belongs to
# another chat whose id starts with '<sid>:' (main 25a897b61a0, 18a711608f6, b358b1e6a80, 99ff4d04ccf).
_SESSION_KEY_PREFIXES = json.dumps(["gateway.prompts.v1.", "codex.persistent_turn.v1.", "gateway.queue_hold.v1.",
                                    "gateway.api.settings.v1."])
_SESSION_META = _q("session_meta", """DELETE FROM state_meta
    WHERE key IN (SELECT p.value || v.session_id FROM _del_victims v CROSS JOIN json_each(?1) p)
       OR rowid IN (SELECT s.rowid FROM _del_victims v CROSS JOIN state_meta s
                    ON s.key >= ?2 || v.session_id || ':' AND s.key < ?2 || v.session_id || ';'
                    WHERE instr(substr(s.key, length(?2) + length(v.session_id) + 2), ':') = 0)""",
    reason=_TEMP_REASON, expect="SCAN v")
_SESSIONS = _q("sessions", "DELETE FROM sessions WHERE id IN (SELECT session_id FROM _del_victims)")

_EMPTY_FACTS = _q("if_empty.facts", f"""SELECT s.title IS NULL,
        NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG}),
        NOT EXISTS (SELECT 1 FROM links k INDEXED BY links_from WHERE k.from_session_id = s.id),
        {leased("s.id", "?2")},
        EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.status = 'unknown')
            OR EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.id AND r.status = 'unknown'),
        EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.status != 'terminal')
            OR EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.id AND r.status != 'terminal')
    FROM sessions s WHERE s.id = ?1""",
    reason="one session by primary key, each fact an index seek, and " + CONVERSATION_KEY_REASON, expect="SEARCH l USING")

# ------------------------------------------------------------------ projections.db, after the commit

from ..projections.rollup import _DROP as _ROLLUP_DROP
from .projections_maint import bump_session_projection_revision
_PURGE_FED = _q("purge.fed", """INSERT OR IGNORE INTO search_purge(docid)
    SELECT d.docid FROM json_each(?1) j CROSS JOIN search_doc d ON d.session_id = j.value""",
    reason="the victims' fed docs: one search_doc_session range per deleted session (the JSON array)",
    expect="search_doc_session (session_id=?)")
_PURGE_COLLECTED = _q("purge.collected", """INSERT OR IGNORE INTO search_purge(docid)
    SELECT CAST(j.value AS INTEGER) FROM json_each(?1) j""",
    reason="the docids the delete transaction collected (a JSON array, O(victim entries))", expect="SCAN j")


# ------------------------------------------------------------------ helpers

def _rows(conn: Any, sql: str, params: Any = ()) -> list[tuple]:
    return [tuple(r) for r in conn.execute(sql, params).fetchall()]


def _prepare(conn: Any) -> None:
    """Empty the TEMP tables, creating them first only on a writer the open hook has not prepared (the clear fails to
    prepare there with ``no such table``)."""
    try:
        for sql in _CLEAR:
            conn.execute(sql)
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
        for sql in _TEMP:
            conn.execute(sql)
        for sql in _CLEAR:
            conn.execute(sql)


def _temp_tables_on_open(holder: Any) -> None:
    """Create the TEMP tables on a writable holder's state.db writer once it opens (a TEMP table lives per connection,
    so every engine statement prepares against it from the first write on); ``_prepare`` still guarantees them."""
    writer = getattr(holder, "_writers", {}).get("state")
    if writer is not None:
        for sql in _TEMP:
            writer.execute(sql)


register_open_hook(_temp_tables_on_open)


def local_conversations(conn: Any) -> dict[str, list[str]]:
    """Every member of a local reset/compression conversation (a creation receipt's lineage) mapped to that
    conversation's whole lineage; a session outside any is absent."""
    _superseded, heads = _local_lineages(conn, Graph.lazy(conn))
    out: dict[str, list[str]] = {}
    for lineage in heads.values():
        for sid in lineage:
            out.setdefault(sid, list(lineage))
    return out


def whole_conversations(conn: Any, ids: Sequence[str],
                        conversations: Optional[Mapping[str, list[str]]] = None) -> list[str]:
    """``ids`` without any member of a local conversation whose other members are not all in ``ids`` (a reset or
    compression conversation is swept only whole); ``conversations`` is ``local_conversations`` already read."""
    if not ids:
        return []
    chosen = set(ids)
    if conversations is None:
        conversations = local_conversations(conn)
    return [sid for sid in ids if all(member in chosen for member in conversations.get(sid, (sid,)))]


@contextmanager
def _reader(conn: Any) -> Iterator[Any]:
    """A snapshot read connection of ``conn``'s store (every file attached): inside the caller's write transaction,
    before the engine writes anything, it reads exactly the state the transaction holds. A bare connection reads
    itself."""
    holder = getattr(conn, "_holder", None)
    if holder is None:
        yield conn
        return
    with holder.read(snapshot=True) as reader:
        yield reader


def _chains(conn: Any, ids: Sequence[str], conversations: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """Each id's compression chain, both directions (stale sibling continuations included), plus every member of a
    local conversation it belongs to: every id's component read in one statement, on a reader (the walk reads the
    rollup's recency)."""
    with _reader(conn) as reader:
        graph = Graph.lazy(reader)
        graph.prefetch_components(ids)
        return {sid: _chain_on(graph, sid, conversations) for sid in dict.fromkeys(ids)}


def _chain_on(graph: Graph, sid: str, conversations: Mapping[str, list[str]]) -> list[str]:
    seen = dict.fromkeys([sid])
    frontier = [sid]
    while frontier:
        step = [parent for sid in frontier if (parent := graph.continued_parent(graph.get(sid)))]
        for sid in frontier:
            step += [child for child in graph.continuation_kids(sid)
                     if child in graph and graph.continued_parent(graph.by_id[child]) == sid]
        frontier = [sid for sid in dict.fromkeys(step) if sid not in seen]
        seen.update(dict.fromkeys(frontier))
    for sid in list(seen):
        seen.update(dict.fromkeys(conversations.get(sid, ())))
    return list(seen)


def _resolve(conn: Any, root_ids: Sequence[str]) -> dict[str, str]:
    """Requested id -> the session it deletes: a session names itself; ids naming nothing are absent."""
    return {req: sid for req, sid in _rows(conn, _RESOLVE, (json.dumps(list(root_ids)),))
            if sid is not None}


def compact_result(text: Optional[str]) -> Optional[str]:
    """A retired turn's stored result without the transcript copies it carries (the final response, flags and usage
    stay); text that is not a result object is kept as stored."""
    if not text:
        return text
    try:
        value = load_result(text)
    except ValueError:
        return text
    inner = value.get("result") if isinstance(value, dict) else None
    if not isinstance(inner, dict):
        return text
    value["result"] = {**{k: v for k, v in inner.items() if k not in _TRANSCRIPT_RESULT_FIELDS}, "messages": []}
    return json.dumps(encode_result(value), ensure_ascii=False, separators=(",", ":"))


def _redact_mutations(conn: Any) -> None:
    """Drop the conversation text the victims' mutation receipts quote (a rewound message, a summary, a title); the
    digest, ids and revision stay for an exact retry."""
    redacted = []
    for key, text in _rows(conn, _MUTATIONS):
        result = json.loads(text)
        if any(result.get(field) is not None for field in _TRANSCRIPT_MUTATION_FIELDS):
            result.update((field, None) for field in _TRANSCRIPT_MUTATION_FIELDS if field in result)
            text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            redacted.append((key, text, *receipt_typed(result, text)))
    if redacted:
        conn.executemany(_REDACT_MUTATION, redacted)


def _media_of(payload_json: str, request_id: str, media_root: Optional[str]) -> list[dict[str, Any]]:
    """The native media, the hosted documents named under ``media_root`` and the API media of one admission payload."""
    try:
        payload = json.loads(payload_json)
    except ValueError:
        return []
    if not isinstance(payload, dict):
        return []
    hosted = hosted_document_references(request_id, payload, media_root) if media_root else []
    api = payload.get("api_turn_v1")
    references = [*admission_media_references(payload), *hosted, *(api.get("media", []) if isinstance(api, dict) else [])]
    return [r for r in references if isinstance(r, dict) and isinstance(r.get("path"), str)]


def _victim_pass(conn: Any, *, now: float, expiring: bool, media_root: Optional[str],
                 drop_routes: bool = True) -> tuple[
        list[tuple[str, str, str, int]], tuple[int, ...], tuple[str, ...]]:
    """Retire and delete every session in ``_del_victims`` (filled by the caller). Returns the deleted ids
    ``(id, session_id, kind, first_seq)``, the collected docids and the retired media paths."""
    conn.execute(_IDS)
    ids = _rows(conn, _ID_ROWS)
    docids = tuple(int(r[0]) for r in _rows(conn, _DOCS))
    media: dict[str, tuple[str, str, str]] = {}
    tombstones = []
    for (tid, sid, principal, request, digest, payload, result, sha, status, outcome, intent, ordinal, admitted,
         settled, owner_epoch, generation) in _rows(conn, _TURN_ROWS):
        for reference in _media_of(payload, request, media_root):
            path = reference["path"]
            key = hashlib.sha256(path.encode("utf-8", "surrogatepass")).hexdigest()
            media.setdefault(key, (sid, json.dumps(reference), path))
        if sha is not None:                               # a spilled result: compacted, it is kept with its tombstone
            with _reader(conn) as reader:
                result = fetch_bodies(reader, [sha]).get(sha)
            sha = sha if result is None else None
        record = {"id": tid, "ordinal": ordinal, "intent": intent, "status": status, "outcome": outcome,
                  "result_sha256": sha, "result_text": compact_result(result), "admitted_at": admitted,
                  "settled_at": settled, "retired_at": now, "owner_epoch": owner_epoch, "generation": generation}
        text = json.dumps(record, ensure_ascii=False)
        tombstones.append((tid, principal, sid, request, digest, text, now, *receipt_typed(record, text)))
    if media:
        conn.executemany(_RETIRE_MEDIA, [(key, sid, ref, now, *receipt_typed_text(ref))
                                         for key, (sid, ref, _path) in media.items()])
    archives: set[str] = set()
    for (body,) in _rows(conn, _ARCHIVE_PARTS):
        archives |= retirement_candidates_in_text(body)
    if archives:
        conn.executemany(_RETIRE_SPILLOVER, [(name, json.dumps(name), now, *receipt_typed(name))
                                             for name in sorted(archives)])
    if tombstones:
        conn.executemany(_TOMB_TURN, tombstones)
    _redact_mutations(conn)
    conn.execute(_TOMB_RUNS, (now,))
    conn.execute(_RUN_RECEIPTS)
    conn.execute(_RUNS)
    conn.execute(_DELIVERIES)
    conn.execute(_USAGE)          # before turns: their ON DELETE SET NULL then finds nothing to rewrite
    prefixes = _rows(conn, _PREFIXES_NAMED)
    conn.execute(_MESSAGES)       # parts and reactions go by the cascade
    for statement, named in zip((_PREFIXES, _PREFIX_PROMPTS, _PREFIX_TOOLS), zip(*prefixes)):
        conn.execute(statement, (json.dumps([sha for sha in dict.fromkeys(named) if sha]),))
    conn.execute(_TURNS)
    conn.execute(_SUB_RUNTIME)
    if drop_routes:
        conn.execute(_ROUTES)
    conn.execute(_RUNTIME)
    # A sweep's fence expires, except a generated id's: the search for its conversation's live session stops at the
    # first id that is not retired, so an expired fence would send the next message back to the swept session.
    generated = [r[0] for r in _rows(conn, _GENERATED)] if expiring else []
    conn.execute(_RETIRED, (now, int(expiring), json.dumps(generated)))
    conn.execute(_CREATE_RECEIPTS)
    conn.execute(_API_RECEIPTS)   # a declared conversation key naming a deleted session refuses every later request
    conn.execute(_DETACH)
    conn.execute(_SESSION_META, (_SESSION_KEY_PREFIXES, PROVIDER_OUTAGE_PREFIX))
    conn.execute(_SESSIONS)       # cascades: links, origins, views, subscriptions, handoffs, leases, automations
    bump_session_projection_revision(conn)
    return ids, docids, tuple(path for _sid, _ref, path in media.values())


def _contract_ids(ids: Sequence[tuple[str, str, str, int]], sessions: Sequence[str]) -> tuple[str, ...]:
    """The deleted contract ids in ``sessions`` order."""
    deleted = {sid for _id, sid, _kind, _seq in ids}
    return tuple(sid for sid in sessions if sid in deleted)


# ------------------------------------------------------------------ the engine

def execute_delete_in_txn(conn: Any, root_ids: Iterable[str], *, mode: DeleteMode = "closure",
                          include_compression_chain: bool = False, skip_guarded: bool = False,
                          refuse_guarded: bool = False, keep_pinned: bool = False,
                          expected_ids: Optional[Sequence[str]] = None, expected_display: Optional[Any] = None,
                          media_root: str = "", now: Optional[float] = None) -> DeleteTxnResult:
    """Delete ``root_ids`` (and, by ``mode``, their closure) on ``conn``, a state.db write connection already inside
    ``BEGIN IMMEDIATE``; never begins or commits.

    - ``closure``: each root with its local conversation (with ``include_compression_chain``, its whole compression
      chain in both directions too) and its recursive delegate children. ``refuse_guarded`` refuses the call when a
      target holds a live turn lease or compression lock (``refusal='guarded'``); ``skip_guarded`` keeps every root
      whose closure holds one or holds live ledger work; ``keep_pinned`` refuses a pinned root (``'session_pinned'``);
      live ledger work refuses the call (``'unknown_execution'`` when any is unknown, else ``'session_busy'``).
      ``expected_ids`` (the targets ``delete`` would take) and ``expected_display`` (``{id: DISPLAY wire rows}``)
      delete nothing when they no longer hold. The chain variant keeps a guarded root under ``refuse_guarded`` rather
      than refusing.
    - ``if_empty``: the one root only when untitled, message-less, childless, alone in its lineage, not leased and
      with an idle ledger; an expiring retirement.
    - ``empty``: every ended, unarchived, unpinned, message-less session with an idle ledger, never a continuation of a
      pinned segment; surviving children are detached, never cascaded; ``root_ids`` is ignored.
    - ``stale_open``: every open, untitled, message-less session of a ``STALE_OPEN_EMPTY_SOURCES`` source started and
      idle past ``STALE_OPEN_EMPTY_MIN_AGE``, unpinned (nor a continuation of a pinned segment), unleased and with an
      idle ledger; a local conversation goes whole or not at all; ``root_ids`` is ignored.
    - ``never_active``: ``closure`` with ``skip_guarded`` and an expiring retirement (the never-active route sweep).
    """
    now = time.time() if now is None else float(now)
    roots = [str(r) for r in dict.fromkeys(root_ids) if r]
    root = media_root or None
    _prepare(conn)
    if mode in ("closure", "never_active", "discard"):
        return _closure(conn, roots, mode=mode, chain=include_compression_chain,
                        skip_guarded=skip_guarded or mode == "never_active", refuse_guarded=refuse_guarded,
                        keep_pinned=keep_pinned, expected_ids=expected_ids, expected_display=expected_display,
                        media_root=root, now=now, drop_routes=(mode != "discard"))
    if mode == "if_empty":
        return _if_empty(conn, roots[:1], media_root=root, now=now)
    if mode == "empty":
        conn.execute(_EMPTY_SELECT)
        _drop_pinned_tails(conn)
        found = [r[0] for r in _rows(conn, _VICTIM_ROWS)]
        partial = sorted(set(found) - set(whole_conversations(conn, found)))   # a local conversation goes only whole
        if partial:
            conn.execute(_DROP_VICTIMS, (json.dumps(partial),))
        return _sweep(conn, mode, media_root=root, now=now)
    if mode == "stale_open":
        cutoff = now - STALE_OPEN_EMPTY_MIN_AGE.total_seconds()
        found = [r[0] for r in _rows(conn, _STALE_SELECT, (json.dumps(list(STALE_OPEN_EMPTY_SOURCES)), cutoff, now))]
        return _retire_selected(conn, whole_conversations(conn, found), mode=mode, expiring=True, media_root=root,
                                now=now, spare_pinned_tails=True)
    raise ValueError(f"unknown delete mode {mode!r}")


def _drop_pinned_tails(conn: Any) -> None:
    tails = [r[0] for r in _rows(conn, _PINNED_TAIL)]
    if tails:
        conn.execute(_DROP_VICTIMS, (json.dumps(tails),))


def _sweep(conn: Any, mode: str, *, media_root: Optional[str], now: float) -> DeleteTxnResult:
    victims = sorted(r[0] for r in _rows(conn, _VICTIM_ROWS))
    if not victims:
        return DeleteTxnResult(mode=mode)
    ids, docids, media = _victim_pass(conn, now=now, expiring=True, media_root=media_root)
    return DeleteTxnResult(mode=mode, deleted=_contract_ids(ids, victims), docids=docids, media_paths=media)


def retire_selected(conn: Any, session_ids: Sequence[str], *, mode: str = "closure", expiring: bool,
                    media_root: Optional[str], now: Optional[float] = None,
                    spare_pinned_tails: bool = False) -> DeleteTxnResult:
    """Delete exactly ``session_ids`` (a sweep's selection: sessions only, no closure) on ``conn`` inside its open write
    transaction: retired, children detached; with ``spare_pinned_tails`` a continuation of a pinned segment is kept."""
    _prepare(conn)
    return _retire_selected(conn, session_ids, mode=mode, expiring=expiring, media_root=media_root,
                            now=time.time() if now is None else float(now), spare_pinned_tails=spare_pinned_tails)


def _retire_selected(conn: Any, session_ids: Sequence[str], *, mode: str, expiring: bool, media_root: Optional[str],
                     now: float, spare_pinned_tails: bool = False) -> DeleteTxnResult:
    if not session_ids:
        return DeleteTxnResult(mode=mode)
    conn.execute(_VICTIMS_FROM_JSON, (json.dumps(list(dict.fromkeys(session_ids))),))
    if spare_pinned_tails:
        _drop_pinned_tails(conn)
    victims = {r[0] for r in _rows(conn, _VICTIM_ROWS)}
    if not victims:
        return DeleteTxnResult(mode=mode)
    order = [sid for sid in dict.fromkeys(session_ids) if sid in victims]
    ids, docids, media = _victim_pass(conn, now=now, expiring=expiring, media_root=media_root)
    return DeleteTxnResult(mode=mode, deleted=_contract_ids(ids, order), docids=docids, media_paths=media)


def _closure(conn: Any, roots: Sequence[str], *, mode: str, chain: bool, skip_guarded: bool, refuse_guarded: bool,
             keep_pinned: bool, expected_ids: Optional[Sequence[str]], expected_display: Optional[Any],
             media_root: Optional[str], now: float, drop_routes: bool = True) -> DeleteTxnResult:
    if chain and refuse_guarded:
        # The chain variant takes the bulk path, where a guarded root is kept rather than refused.
        skip_guarded, refuse_guarded = True, False
    resolved = _resolve(conn, roots)
    if not resolved:
        return DeleteTxnResult(mode=mode)
    conversations = local_conversations(conn)
    chains = _chains(conn, list(resolved.values()), conversations) if chain else {}
    members: dict[str, list[str]] = {}
    for req, sid in resolved.items():
        members[req] = chains[sid] if chain else list(dict.fromkeys([sid, *conversations.get(sid, ())]))
    conn.executemany(_SEED, [(req, sid) for req, found in members.items() for sid in found])
    conn.execute(_CLOSURE)
    guarded, unknown, busy, pinned = set(), set(), set(), set()
    for req, lease, live_unknown, live, pin in _rows(conn, _GUARDS, (now,)):
        for flag, into in ((lease, guarded), (live_unknown, unknown), (live, busy), (pin, pinned)):
            if flag:
                into.add(req)
    skipped = (guarded | busy) if skip_guarded else set()
    if refuse_guarded and guarded:
        return DeleteTxnResult(mode=mode, guarded=tuple(sorted(guarded)), refusal="guarded")
    if keep_pinned and pinned:
        return DeleteTxnResult(mode=mode, pinned=tuple(sorted(pinned)), refusal="session_pinned")
    if skipped:
        conn.execute(_DROP_ROOTS, (json.dumps(sorted(skipped)),))
    closure = _rows(conn, _CLOSURE_ROWS)
    order = _target_order(roots, members, closure)
    if expected_ids is not None and set(map(str, expected_ids)) != set(order):
        return DeleteTxnResult(mode=mode)
    if expected_display is not None and not _display_holds(conn, expected_display):
        return DeleteTxnResult(mode=mode)
    if (unknown | busy) - skipped:
        refusal = "unknown_execution" if unknown - skipped else "session_busy"
        return DeleteTxnResult(mode=mode, guarded=tuple(sorted(skipped)), refusal=refusal)
    if not closure:
        return DeleteTxnResult(mode=mode, guarded=tuple(sorted(skipped)))
    conn.execute(_VICTIMS_FROM_CLOSURE)
    ids, docids, media = _victim_pass(conn, now=now, expiring=mode == "never_active", media_root=media_root,
                                      drop_routes=drop_routes)
    return DeleteTxnResult(mode=mode, deleted=_contract_ids(ids, order), guarded=tuple(sorted(skipped)),
                           docids=docids, media_paths=media)


def _target_order(roots: Sequence[str], members: Mapping[str, list[str]],
                  closure: Sequence[tuple[str, str, int]]) -> list[str]:
    """The sessions a closure deletes, as ``delete_targets`` orders them: per requested root, the root, its other
    lineage members sorted, then its delegates sorted."""
    by_root: dict[str, list[tuple[str, int]]] = {}
    for root, sid, depth in closure:
        by_root.setdefault(root, []).append((sid, depth))
    out: list[str] = []
    for req in roots:
        if req not in by_root:
            continue
        found = members[req]
        held = {sid for sid, _depth in by_root[req]}
        lineage = sorted(s for s in found[1:] if s in held and s != found[0])
        delegates = sorted(s for s, depth in by_root[req] if depth > 0 and s not in found)
        out.extend([found[0], *lineage, *delegates])
    return list(dict.fromkeys(out))


def _display_holds(conn: Any, expected: Any) -> bool:
    """Whether every ``{id: rows}`` of ``expected`` still names a stored session whose DISPLAY view reads exactly
    ``rows`` in wire shape."""
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    from ..conversation._paging import read_rows
    wanted = {str(k): v for k, v in dict(expected).items()}
    held = _resolve(conn, list(wanted))
    if set(wanted) - set(held):
        return False
    with _reader(conn) as reader:                  # the DISPLAY read fills spilled bodies from payloads.db
        for session_id, rows in wanted.items():
            current = [row.as_wire_row() for row in read_rows(reader, session_id,
                                                              TranscriptRead(view=TranscriptView.DISPLAY))]
            if current != [dict(row) for row in rows]:
                return False
    return True


def _if_empty(conn: Any, roots: Sequence[str], *, media_root: Optional[str], now: float) -> DeleteTxnResult:
    if not roots:
        return DeleteTxnResult(mode="if_empty")
    sid = roots[0]
    found = _rows(conn, _EMPTY_FACTS, (sid, now))
    if not found:
        return DeleteTxnResult(mode="if_empty")
    untitled, messageless, childless, leased, unknown, busy = found[0]
    if leased:
        return DeleteTxnResult(mode="if_empty", guarded=(sid,))
    if local_conversations(conn).get(sid, [sid]) != [sid]:
        return DeleteTxnResult(mode="if_empty")
    if not (untitled and messageless and childless):
        return DeleteTxnResult(mode="if_empty")
    if unknown or busy:
        return DeleteTxnResult(mode="if_empty", refusal="unknown_execution" if unknown else "session_busy")
    return _retire_selected(conn, [sid], mode="if_empty", expiring=True, media_root=media_root, now=now)


def post_commit_purge(holder: Any, result: DeleteTxnResult) -> None:
    """After the delete transaction committed: drop the victims' ``session_rollup`` rows and queue ``result.docids``
    (plus the victims' ``search_doc_session`` docids) into ``search_purge`` on projections.db. Never deletes a
    ``search_doc`` row. A failure here is logged, never raised: the state.db delete already committed, the rollup's
    reconciliation drops orphaned rollup rows, and ``rebuild_search_index`` recovers any unqueued search postings."""
    sessions = [sid for sid in dict.fromkeys(result.deleted) if sid]
    if sessions:
        from ..conversation.usage import invalidate_session_caches
        invalidate_session_caches(holder, sessions)
    if not sessions and not result.docids:
        return

    def write(conn: Any) -> None:
        if sessions:
            targets = json.dumps(sessions)
            conn.execute(_ROLLUP_DROP, (targets,))
            conn.execute(_PURGE_FED, (targets,))
        if result.docids:
            conn.execute(_PURGE_COLLECTED, (json.dumps(list(result.docids)),))
    try:
        holder.write(write, file="projections")
    except Exception:  # health: allow BLE001 -- the state.db delete committed; the purge queue is best effort
        logger.warning("sqlite-v2 delete: queueing %d docids for purge failed", len(result.docids), exc_info=True)
