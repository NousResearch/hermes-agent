"""Listings, counts and multi-row reads of the sqlite-v2 session repository.

An unbounded listing reads the store's session graph once (``sessions.catalog``, narrow rows); a bounded one walks
growing batches of candidates. Each applies the contract's filters, orders and lineage rules, then reads the full rows
of the ids it returns in one statement (``sessions.rows``), their previews in one and any branch first messages in one,
never one per listed session.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Optional, Sequence, cast

from persistence import PermanentStoreError, SessionId
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID, OwnerRule
from persistence.conversation.sessions import (
    AUTO_LOAD_SCAFFOLD_PREFIX, BOUNDARY_END_REASONS, CANONICAL_BOT_CHAT_TITLE, END_REASON_COMPRESSION, BotChatHead,
    INTERNAL_LISTING_SOURCES, LOCAL_CHAT_PREFIX, SKILL_SCAFFOLD_PREFIX, CronRunEntry, CronRunIdentity, LiveListingFacts,
    LiveListingRow, PendingAdmissionRef, PickerFacts, PickerRoot, PickerSegment, RecentBrowseQuery,
    RecentBrowseTimeout, RecentSessionEntry, RosterSession, RosterSessions, RosterWorker, SessionCountQuery,
    SessionCwdUsage, SessionEdge, SessionFacetEntry, SessionLifecycleStatus, SessionListEntry, SessionOrder,
    SessionQuery, SessionRecencyEntry, SessionWindow, SkillScaffoldedSession, ERROR_FINISH_REASONS,
)
from persistence.gateway.routing import TOPIC_SCHEMA_META_KEY
from session_rules.legacy_local import same_owner

from .. import sql_registry
from ..projections import rollup
from ._session_handoff import CONTENT_SLOT, DISPLAY_METADATA_SLOT, PART_TEXT, SLOT_OF_CELL, SUMMARY_SLOT, part_cell
from ._session_graph import (
    RESET_REASONS, Graph, Node, _trusted_start, activity_nodes, bounded_nodes, delegate_children, descendant_nodes,
    is_listable_child, is_voice_chat, newest_prefix, nodes, recency_key, walk_end,
)
from ._session_rows import (
    BOUNDS, SIDECAR_CONFIG_KEYS, ListedPrompts, Row, TotalsLoader, build_record, listed_digests, live_counts, load_now,
    projected_revisions, read_rows, record_source, totals_loader,
)

if TYPE_CHECKING:
    from .sessions import SQLiteV2SessionRepository

__all__ = [
    "RESET_REASONS", "count_at_least", "count_by_source", "count_empty", "count_sessions", "cron_run_identity",
    "delete_targets", "descendants", "distinct_session_cwds", "first_session_started_at", "in_workspace",
    "is_empty_candidate", "is_message_less", "lifecycle_statuses", "list_cron_job_runs", "list_gateway_sessions",
    "list_recent_sessions", "list_sessions", "list_skill_scaffolded_sessions", "list_unlinked_telegram_sessions",
    "live_listing_facts", "longest_session_id", "numbered_titles", "picker_session_facts", "previews_for",
    "resolve_id", "roster_sessions", "rows_matching", "search_by_id", "search_sessions", "summary", "under",
]

_PREVIEW_MAX_CHARS = 60
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_LEGACY_CRON_RUN_ID = re.compile(r"^cron_(.+)_\d{8}_\d{6}$")
_LEGACY_CRON_STAMP = re.compile(r"[0-9]{8}_[0-9]{6}")
_CRON_REQUEST_PREFIX = "cron:"
_MSG = "('message','observation','compaction')"
_ACTIVE = """NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
                         WHERE c.session_id = m.session_id AND c.kind != 'message' AND c.kind IN ('compaction','prune','rewind')
                           AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
    AND NOT EXISTS (SELECT 1 FROM messages e INDEXED BY messages_edit_target
                    WHERE e.session_id = m.session_id AND e.kind = 'edit' AND e.to_seq = m.seq AND e.edit_op = 'deactivate')"""
_DISPLAY_KIND_SLOT = SLOT_OF_CELL["display_kind"][0]
# The content a display read shows (the content part, never the model-only api_content), and the display flags
# that keep a row out of every listing: a hidden or failed-turn display kind, a model-only display metadata mark.
_TEXT = part_cell(CONTENT_SLOT, "p.body")
_SHOWN = f"""COALESCE({part_cell(_DISPLAY_KIND_SLOT, "p.body")}, '') NOT IN ('hidden', 'failed_turn')
      AND COALESCE({part_cell(DISPLAY_METADATA_SLOT,
                              f"(SELECT CASE WHEN json_valid(v) THEN json_extract(v, '$.model_only') END FROM (SELECT {PART_TEXT} AS v))")}, 0) = 0"""
# The requested ids of the JSON array ?1 that name a session, each with its session id.
# Row m inside its addressed session's seq range (``b`` of :data:`BOUNDS`, the session's whole log).
_IN_ROW = "m.session_id = b.sid AND m.seq >= b.lo AND m.seq < b.hi"

# The owner and lineage of every creation receipt whose lineage is an array of two or more members (only those can be
# a reset chain), from the typed columns (``receipt_typed``: a string owner, an array lineage, else NULL); the receipt
# bodies are not read.
_LOCAL_RECEIPTS = sql_registry.declare(
    "sessions.local_receipts", "user read",
    """SELECT k.key, k.r_session_id, k.r_lineage FROM receipts k INDEXED BY receipts_create_cover
    WHERE k.key >= 'create:' AND k.key < 'create;' AND k.kind = 'create' AND k.r_lineage IS NOT NULL
      AND json_array_length(k.r_lineage) >= 2""",
    reason="the creation receipts' key range (one per local conversation), read once per listing from the covering "
           "partial index of the creation receipts' typed columns",
    expect="SEARCH k USING COVERING INDEX receipts_create_cover (key>? AND key<?)",
)
_LAST_ROWS = sql_registry.declare(
    "sessions.last_rows", "user read",
    f"""WITH {BOUNDS}
    SELECT b.id, m.role, m.finish_reason,
           EXISTS (SELECT 1 FROM parts p WHERE p.message_id = m.id AND p.kind = 'tool_call')
    FROM b LEFT JOIN messages m ON m.id = (
        SELECT m.id FROM messages m WHERE {_IN_ROW} AND m.kind IN {_MSG} ORDER BY m.seq DESC LIMIT 1)""",
    reason="one row per requested id (the JSON array), each a backward walk of its session's log to the newest entry",
    expect="SCAN j",
)
_LAST_LINES = sql_registry.declare(
    "sessions.last_lines", "user read",
    f"""WITH {BOUNDS}
    SELECT b.id, (SELECT {_TEXT} FROM messages m
        WHERE {_IN_ROW} AND m.kind = 'message' AND m.role IN ('user','assistant') AND {_ACTIVE}
          AND trim(COALESCE({_TEXT}, '')) != ''
        ORDER BY m.seq DESC LIMIT 1)
    FROM b""",
    reason="one row per requested id (the JSON array), each a backward walk of its session's log to the newest "
           "dialogue line",
    expect="SCAN j",
)
# The eight newest shown assistant replies with text of each id (newest first), for the display projection to pick:
# each as [content format, content, compressed-summary mark, whether it calls tools]. A reply archived by a
# compaction stays a candidate; a rewound or deactivated one does not.
_LAST_REPLIES = sql_registry.declare(
    "sessions.last_replies", "user read",
    f"""WITH {BOUNDS}
    SELECT b.id, (SELECT json_group_array(json(t)) FROM (SELECT json_array(
            {part_cell(CONTENT_SLOT, "p.format")}, {_TEXT},
            EXISTS (SELECT 1 FROM parts s WHERE s.message_id = m.id AND s.ordinal = {SUMMARY_SLOT}),
            EXISTS (SELECT 1 FROM parts c WHERE c.message_id = m.id AND c.kind = 'tool_call')) AS t FROM messages m
        WHERE {_IN_ROW} AND m.kind = 'message' AND m.role = 'assistant'
          AND NOT EXISTS (SELECT 1 FROM messages r INDEXED BY messages_edits_seq
                          WHERE r.session_id = m.session_id AND r.kind != 'message' AND r.kind = 'rewind'
                            AND r.seq > m.seq AND m.seq BETWEEN r.from_seq AND r.to_seq)
          AND NOT EXISTS (SELECT 1 FROM messages d INDEXED BY messages_edit_target
                          WHERE d.session_id = m.session_id AND d.kind = 'edit' AND d.to_seq = m.seq
                            AND d.edit_op = 'deactivate')
          AND trim(COALESCE({_TEXT}, '')) != '' AND {_SHOWN}
        ORDER BY m.seq DESC LIMIT 8))
    FROM b""",
    reason="one row per requested id (the JSON array), each a backward walk of its session's log to its eight newest "
           "replies",
    expect="SCAN j",
)
# Each titled candidate's first user entry with text, its full content (a spilled body from payloads.db).
_FIRST_USER_TEXTS = sql_registry.declare(
    "sessions.first_user_texts", "user read",
    f"""WITH {BOUNDS}
    SELECT b.id, (SELECT {part_cell(CONTENT_SLOT, PART_TEXT)} FROM messages m WHERE {_IN_ROW} AND m.kind = 'message'
                         AND m.role = 'user' AND {_TEXT} IS NOT NULL ORDER BY m.created_at, m.id LIMIT 1)
    FROM b""",
    reason="one row per titled candidate (the JSON array), each its first user entry with text in its session's log",
    expect="SCAN j",
)
_FIRST_BRANCH = sql_registry.declare(
    "sessions.first_branch_messages", "user read",
    f"""SELECT j.key, (SELECT {_TEXT} FROM messages m
        WHERE m.session_id = j.key AND m.kind = 'message' AND m.role = 'user'
          AND CASE WHEN json_type(j.value, '$.fork') = 'integer' THEN m.id > json_extract(j.value, '$.fork')
                   ELSE m.created_at >= json_extract(j.value, '$.at') END
          AND trim(COALESCE({_TEXT}, '')) != '' AND {_SHOWN}
        ORDER BY m.seq LIMIT 1)
    FROM json_each(?1) j""",
    reason="one row per listed branch (the JSON object), each a forward walk of its own log past the fork point",
    expect="SCAN j",
)
_PINNED = sql_registry.declare(
    "sessions.pinned", "user read",
    "SELECT session_id FROM session_views WHERE pinned = 1",
    reason="the pinned rows a listing appends: one pass over session_views (one row per viewed session, a few columns)",
    expect="SCAN session_views",
)
# The longest reach of a lineage walk (a cycle or a corrupt chain stops there).
_LINEAGE_CAP = 10_000
# SQLite VM steps between deadline checks of a recent-session browse, and the clock it reads.
_DEADLINE_STEPS = 4000
_clock = time.monotonic
_TURNS_OF = sql_registry.declare(
    "sessions.turns_of", "user read",
    """SELECT j.value FROM json_each(?1) j WHERE EXISTS (SELECT 1 FROM turns t WHERE t.session_id = j.value)""",
    reason="one row per candidate id (the JSON array), each a probe of its admissions",
    expect="SCAN j",
)
# The stored origin cells a ``SenderScope`` judges, of each id of the JSON array ?1 (``RecentBrowseQuery.sender_scope``).
_SCOPE_CELLS = sql_registry.declare(
    "sessions.sender_scope_cells", "user read",
    """SELECT j.value, o.source, o.user_id, o.chat_id, o.chat_type
    FROM json_each(?1) j LEFT JOIN session_origins o ON o.session_id = j.value""",
    reason="one row per id of the browse's candidates, roots and tips (the JSON array), each its origin by primary key",
    expect="SCAN j",
)
_CRON_TURNS = sql_registry.declare(
    "sessions.cron_turns", "user read",
    """SELECT t.session_id, t.request_id, t.ordinal FROM turns t INDEXED BY turns_principal_request
    WHERE t.request_id >= ?1 AND t.request_id < ?2 AND t.principal_id = ?3""",
    reason="a range of the cron request ids of one job (turns_principal_request), bounded by that job's runs",
    expect="turns_principal_request (request_id>? AND request_id<?)",
)
_CRON_LEGACY_IDS = sql_registry.declare(
    "sessions.cron_legacy_ids", "user read", "SELECT id FROM sessions WHERE id >= ?1 AND id < ?2",
)
_SESSION_TURNS = sql_registry.declare(
    "sessions.session_turns", "user read",
    """SELECT request_id, ordinal FROM turns WHERE session_id = ?1 AND principal_id = ?2 ORDER BY ordinal""",
)
_LIVE_TURNS = sql_registry.declare(
    "sessions.live_turns", "user read",
    """SELECT t.session_id, t.id, t.ordinal, t.status, t.started_at FROM json_each(?1) j
    CROSS JOIN turns t INDEXED BY p1_turns_live_cover ON t.session_id = j.value AND t.status != 'terminal'
    ORDER BY t.session_id, t.ordinal""",
    reason="the live admissions of the requested ids (the JSON array) on p1_turns_live_cover, ordered per session",
    expect="p1_turns_live_cover (session_id=?)",
)
_POLICY_RECEIPTS = sql_registry.declare(
    "sessions.policy_receipts", "user read",
    """SELECT j.value, r.result_json FROM json_each(?1) j
    CROSS JOIN receipts r ON r.key = 'create:' || j.value AND r.kind = 'create'""",
    reason="one row per requested id (the JSON array), each a primary-key seek of its creation receipt",
    expect="SCAN j",
)
_TOPIC_BOUND = sql_registry.declare(
    "sessions.topic_bound", "user read",
    "SELECT j.value FROM json_each(?1) j WHERE EXISTS (SELECT 1 FROM topic_bindings b WHERE b.session_id = j.value)",
    reason="one row per candidate id (the JSON array), each a probe of topic_bindings_session",
    expect="SCAN j",
)
_TOPIC_MODES = sql_registry.declare(
    "sessions.topic_modes", "user read", "SELECT EXISTS (SELECT 1 FROM state_meta WHERE key = ?1)",
)
_COUNT_AT_LEAST = sql_registry.declare(
    "sessions.count_at_least", "hot read",
    """SELECT COUNT(*) FROM (SELECT 1 FROM sessions LIMIT ?1 + 0)""",
    reason="a count bounded by the asked minimum (LIMIT)",
    expect="SCAN sessions",
)
_FIRST_STARTED = sql_registry.declare(
    "sessions.first_started", "analytics", "SELECT MIN(created_at) FROM sessions",
)
_LONGEST = sql_registry.declare(
    "sessions.longest", "analytics",
    """WITH rs(m) AS (SELECT COALESCE(MAX(msg_through), 0) FROM pj.rollup_state),
    c(sid, n) AS (SELECT session_id, entry_count FROM pj.session_rollup
                  UNION ALL
                  SELECT session_id, COUNT(*) FROM messages NOT INDEXED
                  WHERE id > (SELECT m FROM rs) AND kind IN ('message','observation','compaction') GROUP BY session_id
                  UNION ALL
                  SELECT id, 0 FROM (SELECT id FROM sessions LIMIT 1))
    SELECT sid, SUM(n) FROM c GROUP BY sid ORDER BY 2 DESC LIMIT 1""",
    reason="the rollup's entry counts, any visibility (one pass over session_rollup, analytics class) plus the tail past the fold "
           "watermark by rowid range, never a count per session; one session stands in when no row is counted",
    expect="SCAN pj.session_rollup",
)
# The live sessions whose latest prefix config carries a key (?1, a JSON path), newest first, cut to ?2, by the
# sessions_created walk; a session ended by compression is not live (its continuation carries the key forward).
_CONFIG_KEY_IDS = sql_registry.declare(
    "sessions.config_key_ids", "user read",
    f"""SELECT r.id, r.created_at FROM sessions r INDEXED BY sessions_created
    WHERE COALESCE((SELECT s.end_reason FROM sessions s WHERE s.id = r.id), '') != 'compression'
      AND (SELECT CASE WHEN json_valid(x.model_config_json) THEN json_extract(x.model_config_json, ?1) END
           FROM prefixes x WHERE x.sha256 = {newest_prefix('r.id')}) IS NOT NULL
    ORDER BY 2 DESC LIMIT ?2 + 0""",
    reason="the sessions_created walk newest first, stopping at LIMIT; each row probes its latest prefix entry by "
           "messages_edits and the prefix by primary key",
    expect="sessions_created",
)
# ``sessions.config_key_ids`` for a sidecar key: the addressed id's sidecar set (its runtime row) answers before the
# prefix config, which holds the key only where an older write left it (a migrated store, a config given at create).
# A key's JSON type where it is set (``json_type``: SQL NULL when absent, 'null' for a JSON null), the runtime row's
# first; the key is carried when that type is not 'null', as ``json_extract(...) IS NOT NULL`` reads it above.
_SIDECAR_KEY_PROBE = """COALESCE((SELECT s.end_reason FROM sessions s WHERE s.id = {sid}), '') != 'compression'
      AND COALESCE(
          (SELECT json_type(t.sidecars_json, ?1) FROM session_runtime t WHERE t.session_id = {sid}),
          (SELECT CASE WHEN json_valid(x.model_config_json) THEN json_type(x.model_config_json, ?1) END
           FROM prefixes x WHERE x.sha256 = {newest}))
          != 'null'"""
_CONFIG_KEY_IDS_SIDECARS = sql_registry.declare(
    "sessions.config_key_ids.sidecars", "user read",
    f"""SELECT r.id, r.created_at FROM sessions r INDEXED BY sessions_created
    WHERE {_SIDECAR_KEY_PROBE.format(sid="r.id", newest=newest_prefix("r.id"))}
    ORDER BY 2 DESC LIMIT ?2 + 0""",
    reason="as sessions.config_key_ids, each probed row also reading its runtime row by primary key",
    expect="sessions_created",
)
_RESOLVE_PREFIX = sql_registry.declare(
    "sessions.resolve_prefix", "user read",
    """SELECT id FROM sessions WHERE id >= ?1 AND id < ?2 LIMIT 2""",
)
_RESOLVE_FOLDED = sql_registry.declare(
    "sessions.resolve_folded", "user read",
    """SELECT id FROM sessions WHERE lower(id) LIKE +?1 ESCAPE '\\' LIMIT 2""",
    reason="a case-folded prefix match (the legacy LIKE) when the exact-case range found nothing: a pass over the ids",
    expect="SCAN sessions",
)
# The titled rows whose title starts with the case-folded ``?1`` LIKE prefix, read by the title indexes' ranges of
# every ASCII case spelling of the prefix's head (``?2``, a JSON array of ``[lo, hi)`` pairs): together they hold every
# title the folded match can admit, and the LIKE keeps the ones it does.
_NUMBERED = sql_registry.declare(
    "sessions.numbered_titles", "user read",
    """SELECT s.id, s.title, s.created_at FROM json_each(?2) r
        CROSS JOIN sessions s INDEXED BY sessions_title
        ON s.title >= json_extract(r.value, '$[0]') AND s.title < json_extract(r.value, '$[1]')
        WHERE s.title IS NOT NULL AND lower(s.title) LIKE +?1 ESCAPE '\\'""",
    reason="one title-index range per case spelling of the prefix's head (the JSON array, at most 16), the titles "
           "under that head only",
    expect="sessions_title (title>? AND title<?)",
)
#: The most case spellings of a title prefix's head ``numbered_titles`` reads a range for.
_TITLE_SPELLINGS = 16
# The same match over every titled row, for a prefix whose head has no successor string (all maximum code points).
_NUMBERED_FOLDED = sql_registry.declare(
    "sessions.numbered_titles.folded", "user read",
    """SELECT id, title, created_at FROM sessions INDEXED BY sessions_title WHERE title IS NOT NULL
        AND lower(title) LIKE +?1 ESCAPE '\\'""",
    reason="the titled rows only (the partial title index), case-folded as the legacy LIKE: only for a prefix made of "
           "maximum code points, which no index range can bound",
    expect="USING INDEX sessions_title",
)
_MESSAGE_LESS = sql_registry.declare(
    "sessions.message_less", "hot read",
    "SELECT NOT EXISTS (SELECT 1 FROM messages WHERE session_id = ?1 AND kind IN ('message','observation','compaction'))",
)
_STORED_NONE = sql_registry.declare(
    "sessions.stored_none", "user read",
    f"""SELECT COUNT(*) FROM json_each(?1) j
    WHERE NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = j.value AND m.kind IN {_MSG})""",
    reason="one probe of its log per ended session without a live message (the JSON array)",
    expect="SCAN j",
)
_EMPTY_FACTS = sql_registry.declare(
    "sessions.empty_facts", "user read",
    """SELECT NOT EXISTS (SELECT 1 FROM messages WHERE session_id = ?1 AND kind IN ('message','observation','compaction')),
              NOT EXISTS (SELECT 1 FROM links INDEXED BY links_from WHERE from_session_id = ?1), 1""",
)


def _preview_statement() -> str:
    """A listing's preview input of each requested session, the first user text the rollup's previews read
    (``rollup.previews``), shaped as legacy shapes it (``_PREVIEW_RAW_SELECT`` of the legacy provider): a skill or
    auto-load scaffold is its head and tail windows of 400 characters around ``SKILL_EXCERPT_JOINT`` (its first 800
    characters when shorter), newlines and returns as spaces, from the whole text (a spilled body from payloads.db);
    any other text its first ``PREVIEW_CHARS`` characters."""
    from session_rules import turns

    def literal(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    window = 400
    body = "COALESCE(CASE WHEN p.blob_sha256 IS NOT NULL THEN CAST(py.data AS TEXT) END, p.body)"
    flat = f"replace(replace({body}, char(10), ' '), char(13), ' ')"
    # The inline body (a spilled body's inline preview holds its head) tells a scaffold; only a scaffold reads the whole.
    scaffold = (f"(p.body LIKE {literal(turns._SKILL_INVOCATION_PREFIX + '%')}"
                f" OR p.body LIKE {literal(turns._AUTO_LOAD_PREFIX + '%')})")
    raw = (f"CASE WHEN {scaffold} THEN CASE WHEN length({body}) > {2 * window}"
           f" THEN substr({flat}, 1, {window}) || char({ord(turns.SKILL_EXCERPT_JOINT)}) || substr({flat}, -{window})"
           f" ELSE substr({flat}, 1, {2 * window}) END ELSE substr(p.body, 1, {rollup.PREVIEW_CHARS}) END")
    source = f"""FROM messages m CROSS JOIN parts p ON p.message_id = {rollup.PREVIEW_SOURCE}
         LEFT JOIN pl.payloads py ON py.sha256 = p.blob_sha256"""
    at = f"""(SELECT {raw} {source}
         WHERE m.session_id = j.value AND m.seq = r.first_user_seq AND p.kind = 'text' ORDER BY p.ordinal LIMIT 1)"""
    find = f"""(SELECT {raw} {source}
         WHERE m.session_id = j.value AND m.seq > COALESCE(r.head_seq, 0) AND m.kind = 'message' AND m.role = 'user'
           AND p.kind = 'text' AND {rollup.PREVIEW_SHOWN} ORDER BY m.seq, p.ordinal LIMIT 1)"""
    return f"""SELECT j.value, CASE WHEN r.first_user_seq IS NOT NULL THEN {at} ELSE {find} END
    FROM json_each(?1) j LEFT JOIN pj.session_rollup r ON r.session_id = j.value"""


# C4: the preview a listing shows is shaped from the input legacy shapes (a long skill turn's description, not the
# fragment its first 200 characters hold).
_PREVIEWS = sql_registry.declare(
    "sessions.previews", "user read", _preview_statement(),
    reason="one row per requested id from the JSON array: its rollup row by primary key, then the entry its row names "
           "by the (session_id, seq) autoindex, or a walk from the row's head (the start without a row) that stops at "
           "the first user text; a spilled body by the payloads primary key",
    expect="SCAN j",
)


def ascii_lower(text: str) -> str:
    return text.translate(_ASCII_LOWER)


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def shape_preview(raw: Any) -> str:
    """The short first-turn preview a listing shows: a request compaction re-stated is read past its model-only
    replay frame (main 8b0870f13a5)."""
    from session_rules import turns

    text = turns._without_replay_frame(str(raw or "")).strip()
    if not text:
        return ""
    text = text.replace("\n", " ").replace("\r", " ")
    described = turns.describe_skill_invocation(text)
    text = str(described) if described is not None else text.split(turns.SKILL_EXCERPT_JOINT)[0]
    return text[:_PREVIEW_MAX_CHARS] + "..." if len(text) > _PREVIEW_MAX_CHARS else text


def under(path: Optional[str], prefix: str) -> bool:
    """The cwd-prefix match: the prefix itself, or below it (``/`` or ``\\``, ASCII case folded)."""
    if not path:
        return False
    head = prefix.rstrip("/\\") or prefix
    folded = ascii_lower(path)
    return path == head or folded.startswith((ascii_lower(head + "/"), ascii_lower(head + "\\")))


def in_workspace(node: Node | Row, key: str) -> bool:
    """The repo root equals ``key``, or a row without one has its cwd at or under it."""
    head = key.rstrip("/\\") or key
    if node["git_repo_root"]:
        return bool(node["git_repo_root"] == head)
    return under(node["cwd"], head)


def _source_matches(node: Node, sources: Sequence[str], local_created: Optional[Sequence[str]]) -> bool:
    if not local_created:
        return node.source in sources
    if node.source == "local":
        return node["created_source"] in local_created
    return node.source in sources


def _window(rows: list[Any], window: SessionWindow) -> list[Any]:
    if window.limit is None:
        return rows[window.offset:]
    return rows[window.offset:window.offset + window.limit]


def _text_matches(node: Node, needle: str, compact: str) -> bool:
    title = ascii_lower(node["title"] or "")
    if needle in title or needle in ascii_lower(node.id):
        return True
    return bool(compact) and compact in re.sub(r"[-_. ]", "", title)


# ------------------------------------------------------------------ the shared listing machinery


def _admitted_child(graph: Graph, node: Node, include_subagents: bool) -> bool:
    delegate = node.config.get("_delegate_from") is not None
    listable = is_listable_child(graph, node)
    return (listable or delegate) if include_subagents else (listable and not delegate)


def _matches(graph: Graph, node: Node, query: Any, exclude_children: bool) -> bool:
    if exclude_children and not _admitted_child(graph, node, query.include_subagents):
        return False
    if query.sources and not _source_matches(node, query.sources, query.local_created_sources):
        return False
    session_key = getattr(query, "session_key", None)
    if session_key and node["session_key"] != session_key:
        return False
    if node.source in query.exclude_sources:
        return False
    if query.cwd_prefix and not under(node["cwd"], query.cwd_prefix):
        return False
    workspace = getattr(query, "workspace_key", None)
    if workspace and not in_workspace(node, workspace):
        return False
    if query.min_message_count > 0 and not any(graph.by_id[m]["has_min"] == 1 for m in graph.chain_members(node.id)) \
            and not (query.min_message_count <= 1 and (is_voice_chat(node) or node["has_min"] == 2)):
        return False        # a voice-only chat, or one whose only message is kept from the model, clears the 1 floor
    if query.archived_only:
        return node.archived
    return query.include_archived or not node.archived


def _local_lineages(conn: Any, graph: Graph) -> tuple[set[str], dict[str, list[str]]]:
    """``(superseded, heads)`` of the local reset lineages: earlier segments a listing leaves out, and the latest
    segment's whole lineage."""
    superseded: set[str] = set()
    heads: dict[str, list[str]] = {}
    lineages = []
    for _key, owner, text in conn.execute(_LOCAL_RECEIPTS).fetchall():
        if owner is None:
            continue
        lineage = json.loads(text)
        if isinstance(lineage, list) and all(isinstance(s, str) for s in lineage):
            lineages.append(lineage)
    graph.prefetch(sid for lineage in lineages for sid in lineage)
    for lineage in lineages:
        starts = [s for i, s in enumerate(lineage)
                  if i == 0 or ((graph.get(lineage[i - 1]) and graph.by_id[lineage[i - 1]].end_reason) == "session_reset")]
        superseded.update(starts[:-1])
        heads[starts[-1]] = lineage
    return superseded, heads


@dataclasses.dataclass
class _Pick:
    """One listed row before its full row is read: the node, the tip it surfaces (a projected root) and its lineage."""

    node: Node
    surfaced: str
    root_id: Optional[str] = None
    lineage_ids: tuple[str, ...] = ()


def _picks(graph: Graph, rows: Sequence[Node], *, project: bool,
           heads: Optional[Mapping[str, list[str]]] = None) -> list[_Pick]:
    out = []
    for node in rows:
        surfaced, root_id, chain = node.id, None, []
        if project and node.end_reason == END_REASON_COMPRESSION:
            chain = graph.forward_chain(node.id)
            if len(chain) > 1 and chain[-1] in graph:
                surfaced, root_id = chain[-1], node.id
            else:
                chain = []
        found = (heads or {}).get(root_id or node.id)
        lineage = list(dict.fromkeys([*found, *chain])) if found is not None else chain
        out.append(_Pick(node, surfaced, root_id, tuple(lineage)))
    return out


def _projected(root: Row, tip: Row) -> Row:
    """A compression root carrying its tip's surfaced fields; the root keeps its start and its accounting. The tip's
    turn clock is the running conversation's (main bf36de2f71f)."""
    merged = Row(root)
    for key in ("id", "next_start", "ended_at", "end_reason", "model", "usage_model", "system_prompt", "cwd",
                "git_branch", "git_repo_root", "turn_started_at", "lease_revision", "lease_generation"):
        merged[key] = tip[key]
    merged["prompt_sha256"] = tip.get("prompt_sha256", tip["system_prompt_sha256"])   # the prompt it carries
    merged._decoded = root._decoded                                                   # the root's config, decoded
    if tip["title"] is not None:
        merged["title"] = tip["title"]
    return merged


def _compact(row: Row) -> Row:
    compact = Row(row)
    compact["system_prompt"] = None
    compact["prompt_sha256"] = None
    compact._decoded = row._decoded
    compact["git_generation"] = 0
    return compact


def _entries(repo: SQLiteV2SessionRepository, conn: Any, graph: Graph, picks: Sequence[_Pick], *,
             compact: bool = False, include_preview: bool = True, branches: bool = True) -> list[SessionListEntry]:
    """The listing entries of ``picks``: their rows in one statement, previews in one, branch first messages in one."""
    holder = record_source(repo._holder(), conn)
    wanted = [p.node.id for p in picks] + [p.surfaced for p in picks if p.surfaced != p.node.id]
    rows = {row["id"]: row for row in read_rows(conn, wanted, listed=True)}
    prompts = ListedPrompts(holder)
    counts = live_counts(conn, list(rows.values()))
    previews = _previews(conn, [p.surfaced for p in picks]) if include_preview else {}
    firsts = _first_branch_messages(conn, [rows[p.node.id] for p in picks if p.node.id in rows]) if branches else {}
    out = []
    for pick in picks:
        row = rows.get(pick.node.id)
        if row is None:
            continue
        loader = totals_loader(holder, row)
        known = counts.get(pick.surfaced if pick.root_id is not None else row["id"])
        if pick.root_id is not None and pick.surfaced in rows:
            tip = rows[pick.surfaced]
            # A projected root counts its tip's entries and lists its tip's transcript revision (main fe933998a32);
            # it keeps its usage and its rewind count.
            loader = TotalsLoader(totals_loader(holder, tip).counts if known is None else loader.counts, loader.usage,
                                  projected_revisions(holder, row, tip))
            row = _projected(row, tip)
        if compact:
            row = _compact(row)
        digests = listed_digests(row)
        record = build_record(row, resolve_pin=False, loader=loader, known=known, digests=digests,
                              listed_prompt=prompts.of(digests[0]))
        surfaced_node = graph.by_id.get(pick.surfaced)
        last_active = surfaced_node.last_active() if surfaced_node is not None else None
        unread = (surfaced_node.unread() if surfaced_node is not None
                  else (record.last_read_at is not None and float(record.last_read_at) == 0.0))
        out.append(SessionListEntry(
            session=record, preview=previews.get(pick.surfaced, ""),
            unread=unread,
            last_active=last_active, lineage_root_id=SessionId(pick.root_id) if pick.root_id else None,
            lineage_ids=tuple(SessionId(s) for s in pick.lineage_ids),
            continuation_kind="compression" if pick.root_id else None, compact=compact,
            first_branch_message=firsts.get(pick.node.id)))
    load_now(holder, [entry.session for entry in out])
    return out


def _previews(conn: Any, ids: Sequence[str]) -> dict[str, str]:
    wanted = [s for s in dict.fromkeys(ids) if s]
    raw = dict(conn.execute(_PREVIEWS, (json.dumps(wanted),)).fetchall()) if wanted else {}
    return {sid: shape_preview(text) for sid, text in raw.items()}


def _first_branch_messages(conn: Any, rows: Sequence[Row]) -> dict[str, str]:
    """Each branch row's first user message after its fork point, in one statement."""
    branches = {row["id"]: {"fork": row.config.get("_fork_after_row_id"), "at": row["started"]}
                for row in rows if row.config.get("_branched_from")}
    if not branches:
        return {}
    out = {}
    for sid, text in conn.execute(_FIRST_BRANCH, (json.dumps(branches),)).fetchall():
        shaped = shape_preview(text)
        if shaped:
            out[sid] = shaped
    return out


# ------------------------------------------------------------------ list_sessions and its kin


def list_sessions(repo: SQLiteV2SessionRepository, query: SessionQuery, window: SessionWindow, *,
                  compact_rows: bool = False, include_preview: bool = True) -> tuple[SessionListEntry, ...]:
    with repo._read() as conn:
        graph, picks = _listed(conn, query, window)
        return tuple(_entries(repo, conn, graph, picks, compact=compact_rows, include_preview=include_preview))


def _listed(conn: Any, query: SessionQuery, window: SessionWindow) -> tuple[Graph, list[_Pick]]:
    """The graph a listing read and the rows it lists, in order, before their full rows are read."""
    exclude_children = not query.include_children
    bounded = window.limit is not None
    if bounded:
        graph = Graph.lazy(conn, min_messages=query.min_message_count)
    else:
        graph = Graph(conn, min_messages=query.min_message_count)
    superseded, heads = _local_lineages(conn, graph) if exclude_children else (set(), {})
    hidden_ok = query.include_hidden or query.archived_only
    recent = query.order is SessionOrder.LAST_ACTIVE

    def admit(node: Node, filters: Any) -> bool:
        return (node.id not in superseded and (hidden_ok or not node["hidden"])
                and _matches(graph, node, filters, exclude_children)
                and (not recent or _chain_matches(graph, node, filters)))

    def order(rows: list[Node]) -> list[Node]:
        if recent:
            return sorted(rows, key=lambda n: (*recency_key(graph.effective_last_active(n.id)), n.started, n.id),
                          reverse=True)
        return sorted(rows, key=lambda n: (n.started, n.id), reverse=True)

    if bounded:
        archived = True if query.archived_only else (None if query.include_archived else False)
        rows = _stream(conn, graph, recent=recent, want=window.offset + int(window.limit or 0),
                       admit=lambda n: admit(n, query), min_messages=query.min_message_count, archived=archived,
                       hidden=hidden_ok, heads=recent and exclude_children,
                       closure=True, exclude_delegates=exclude_children and not query.include_subagents)
    else:
        rows = [n for n in graph.values() if admit(n, query)]
    rows = _window(order(rows), window)
    if query.include_pinned:
        seen = {n.id for n in rows}
        pinned_query = dataclasses.replace(query, include_archived=True, archived_only=False)
        graph.prefetch_components(r[0] for r in conn.execute(_PINNED).fetchall())
        pins = [n for n in list(graph.values()) if n["pinned"] and n.id not in seen
                and n.id not in superseded and (hidden_ok or not n["hidden"])
                and _matches(graph, n, pinned_query, exclude_children)]
        rows += sorted(pins, key=lambda n: (n.started, n.id), reverse=True)
    project = query.project_compression_tips and exclude_children
    return graph, _picks(graph, rows, project=project, heads=heads)


def _stream(conn: Any, graph: Graph, *, recent: bool, want: int, admit: Callable[[Node], bool],
            min_messages: int = 0, heads: bool = False, archived: Optional[bool] = None, hidden: bool = True,
            exclude_delegates: bool = False, activity: bool = False,
            closure: bool = False, key: Optional[Callable[[Node], Optional[float]]] = None,
            refine: Optional[Callable[[list[Node]], list[Node]]] = None,
            exclude_sources: Sequence[str] = ()) -> list[Node]:
    """The admitted nodes among the most recently active (``recent``) or newest-started sessions, read in growing
    bounded batches until ``want`` of them rank above everything the walk has not read yet, or the store is exhausted.

    The walk reads in the order of its ``walk_key`` (a recency walk: the newest of creation, activity and message
    times, never below the ``key`` a recency listing ranks by, by default the effective recency; a start walk: the
    start and the id), so a node not yet read ranks at most at the last key read and the nodes ranked above it are
    settled. ``closure`` reads each batch's compression components in one statement and offers every node of them,
    so a row ranked by a member read in the batch is offered even when the walk has not reached it; ``heads`` maps
    each node to its compression lineage's root, the row a listing shows; ``archived`` and ``hidden`` filter the walk
    itself by view state (``bounded_nodes``); ``activity`` walks sessions by ``Node.activity_or_start`` instead
    (``activity_nodes``: the walk key is the rank key); ``refine`` filters each batch's admitted nodes in one read. Any
    other selective filter walks past its misses (the stated bound of a filtered listing). A later batch of a recency or
    start walk continues below the floor the batch before it ended at, so no batch reads an earlier one's rows again;
    ``exclude_sources`` drops those sources in an activity walk's statement."""
    if key is None:
        key = lambda n: graph.effective_last_active(n.id)
    admitted: dict[str, Node] = {}
    seen: set[str] = set()
    # The activity walk drops most misses in SQL, so its first batch only needs headroom over ``want``.
    batch = want + max(16, want // 8) if activity else max(16, 2 * want)
    after: Optional[tuple[float, str]] = None
    while True:
        if activity:
            found = activity_nodes(conn, limit=batch, archived=archived, hidden=hidden,
                                   exclude_delegates=exclude_delegates, exclude_sources=exclude_sources)
        else:
            found = bounded_nodes(conn, recent=recent, limit=batch, min_messages=min_messages, archived=archived,
                                  hidden=hidden, exclude_delegates=exclude_delegates,
                                  push_min_messages=refine is None, after=after)
        graph.add(found)
        offered = found
        if closure:
            graph.prefetch_components(n.id for n in found)
            offered = list(graph.values())
        fresh = []
        for node in offered:
            head = graph.get(graph.chain_root(node.id)) if heads else node
            if head is None or head.id in seen:
                continue
            seen.add(head.id)
            if admit(head):
                fresh.append(head)
        for node in refine(fresh) if refine is not None and fresh else fresh:
            admitted[node.id] = node
        if len(found) < batch:
            return list(admitted.values())
        # A start walk orders by (start, id), so a node at or above its last row is settled; a recency walk breaks
        # ties in no order, so only a node strictly above its last key is.
        floor = min((float(n["walk_key"]), n.id) for n in found)
        if recent:
            settled = sum(1 for n in admitted.values() if (k := key(n)) is not None and k > floor[0])
        else:
            settled = sum(1 for n in admitted.values() if (n.started, n.id) >= floor)
        if settled >= want:
            return list(admitted.values())
        if not activity:
            after = walk_end(found, recent=recent)      # the next batch reads on from here, never from the top
        batch *= 4


def _chain_matches(graph: Graph, node: Node, query: SessionQuery) -> bool:
    id_needle = (query.id_query or "").strip().lower()
    search = (query.search_text or "").strip().lower()
    if not id_needle and not search:
        return True
    members = [graph.by_id[m] for m in graph.picker_members(node.id)]
    if id_needle and not any(id_needle in ascii_lower(m.id) for m in members):
        return False
    compact = re.sub(r"[\W_]+", "", search)
    return not search or any(_text_matches(m, search, compact) for m in members)


def previews_for(repo: SQLiteV2SessionRepository, session_ids: Sequence[Any]) -> dict[SessionId, str]:
    wanted = [str(s) for s in dict.fromkeys(session_ids) if s]
    if not wanted:
        return {}
    with repo._read() as conn:
        found = nodes(conn, wanted)
        previews = _previews(conn, [s for s in wanted if s in found])
    return {SessionId(s): previews.get(s, "") for s in wanted if s in found}


def summary(repo: SQLiteV2SessionRepository, session_id: str, *, compact_rows: bool) -> Optional[SessionListEntry]:
    with repo._read() as conn:
        found = nodes(conn, [session_id])
        if session_id not in found:
            return None
        graph = Graph.of(found)
        entries = _entries(repo, conn, graph, [_Pick(found[session_id], session_id)], compact=compact_rows)
    return entries[0] if entries else None


def summaries_by_ids(repo: SQLiteV2SessionRepository, session_ids: Sequence[Any], *, compact_rows: bool,
                     include_preview: bool) -> dict[SessionId, SessionListEntry]:
    """``summary`` of each id in one read (main 10751c14c76): absent ids left out, each id once; without the preview
    neither previews nor branch first messages are read."""
    wanted = [str(s) for s in dict.fromkeys(session_ids) if s]
    if not wanted:
        return {}
    with repo._read() as conn:
        found = nodes(conn, wanted)
        picks = [_Pick(found[sid], sid) for sid in wanted if sid in found]
        if not picks:
            return {}
        entries = _entries(repo, conn, Graph.of(found), picks, compact=compact_rows, include_preview=include_preview,
                           branches=include_preview)
    return {e.session.session_id: e for e in entries}


def search_by_id(repo: SQLiteV2SessionRepository, text: str, *, limit: int, include_archived: bool,
                 sources: Optional[Sequence[str]], exclude_sources: Sequence[str]) -> tuple[SessionListEntry, ...]:
    needle = (text or "").strip().lower()
    if not needle or limit <= 0:
        return ()
    query = SessionQuery(sources=tuple(sources) if sources else None, exclude_sources=tuple(exclude_sources),
                         include_archived=include_archived, order=SessionOrder.LAST_ACTIVE, id_query=needle)

    def rank(pick: _Pick) -> int:
        ids = [v.lower() for v in (pick.surfaced, pick.root_id) if v]
        if needle in ids:
            return 0
        return 1 if any(v.startswith(needle) for v in ids) else 2

    # Rank only the limit * 4 most recently active matches (the contract's candidate window), then read full rows
    # for the ``limit`` kept only.
    with repo._read() as conn:
        graph, picks = _listed(conn, query, SessionWindow(limit=limit * 4))
        kept = [pick for _, pick in sorted(enumerate(picks), key=lambda item: (rank(item[1]), item[0]))[:limit]]
        return tuple(_entries(repo, conn, graph, kept))


def _count_statement() -> str:
    """``count_sessions`` in one statement: each session's ``_matches`` (the count's filters) evaluated in SQL over its
    narrow cells (origin, owner view, newest prefix's config and cwd, parent edge, the parent's end and routing key).
    A config SQLite's JSON reader may read differently from Python's (not ``json_valid``, or holding a NUL) is not
    judged: such sessions come back by id when every other filter admits them, for the caller to judge by decoding."""
    def marked(key: str) -> str:
        # ``Node.config.get(key) is not None``: the last member named ``key`` exists and is not JSON null.
        return f"""COALESCE((SELECT e.type FROM json_each(x.model_config_json) e WHERE e.key = '{key}'
                     ORDER BY e.id DESC LIMIT 1), 'null') <> 'null'"""
    resets = ", ".join(f"'{r}'" for r in RESET_REASONS)
    listable = f"""(k.from_session_id IS NULL OR {marked('_branched_from')} OR {marked('_reset_from')}
        OR (ps.id IS NOT NULL AND (
            (ps.end_reason = 'branched' COLLATE BINARY AND ps.ended_at IS NOT NULL
             AND {_trusted_start('s.created_at')} >= ps.ended_at)
            OR (ps.end_reason COLLATE BINARY IN ({resets}) AND COALESCE(o.session_key, '') <> ''
                AND o.session_key = po.session_key COLLATE BINARY))))"""
    delegate = marked("_delegate_from")
    sure = """(x.model_config_json IS NULL OR (instr(CAST(x.model_config_json AS BLOB), x'00') = 0
                                             AND json_valid(x.model_config_json)))"""
    source = "COALESCE(o.source, '') COLLATE BINARY"
    return f"""SELECT COUNT(*) FILTER (WHERE c.sure AND c.admitted), json_group_array(c.id) FILTER (WHERE NOT c.sure)
    FROM (SELECT s.id AS id, {sure} AS sure,
                 CASE WHEN ?1 = 0 THEN 1 WHEN NOT {sure} THEN 0
                      WHEN ?2 THEN ({listable}) OR ({delegate})
                      ELSE ({listable}) AND NOT ({delegate}) END AS admitted
          FROM sessions s
          LEFT JOIN session_origins o ON o.session_id = s.id
          LEFT JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id
          LEFT JOIN links k ON k.session_id = s.id
          LEFT JOIN sessions ps ON ps.id = k.from_session_id
          LEFT JOIN session_origins po ON po.session_id = ps.id
          LEFT JOIN prefixes x ON x.sha256 = {newest_prefix('s.id')}
          WHERE s.id NOT IN (SELECT value FROM json_each(?10))
            AND (?3 IS NULL OR (CASE WHEN ?4 IS NOT NULL AND {source} = 'local'
                                     THEN o.created_source COLLATE BINARY IN (SELECT value FROM json_each(?4))
                                     ELSE {source} IN (SELECT value FROM json_each(?3)) END) IS 1)
            AND {source} NOT IN (SELECT value FROM json_each(?5))
            AND (?7 IS NULL OR (COALESCE(x.cwd, '') <> '' AND (x.cwd = ?7 COLLATE BINARY
                 OR substr(lower(x.cwd), 1, length(?8)) = ?8 COLLATE BINARY
                 OR substr(lower(x.cwd), 1, length(?9)) = ?9 COLLATE BINARY)))
            AND (?6 = 0 OR (?6 = 2) = (v.archived IS NOT NULL))
            AND (?11 OR COALESCE(v.hidden, 0) = 0)) c"""


_COUNT = sql_registry.declare(
    "sessions.count", "user read", _count_statement(),
    reason="the count reads every session once (the store-wide count the call makes, as legacy's); per session every "
           "join is a primary-key or index seek and the config's members a walk of its own JSON",
    expect="SCAN s",
)


def _count_in_sql(conn: Any, query: SessionCountQuery, superseded: set[str]) -> tuple[int, list[str]]:
    """``(count, ids)``: the sessions ``_matches`` admits for ``query`` (``min_message_count`` 0), less ``superseded``,
    counted in SQL; ``ids`` are those whose config SQL does not judge (the caller decodes them)."""
    head = (query.cwd_prefix.rstrip("/\\") or query.cwd_prefix) if query.cwd_prefix else None
    archived = 2 if query.archived_only else (0 if query.include_archived else 1)
    params = (int(query.exclude_children), int(query.include_subagents),
              json.dumps(list(query.sources)) if query.sources else None,
              json.dumps(list(query.local_created_sources)) if query.local_created_sources else None,
              json.dumps(list(query.exclude_sources)), archived, head,
              ascii_lower(head + "/") if head is not None else None, ascii_lower(head + "\\") if head is not None else None,
              json.dumps(sorted(superseded)), int(_hidden_counted(query)))
    count, unsure = conn.execute(_COUNT, params).fetchone()
    return int(count), json.loads(unsure) if unsure else []


def _hidden_counted(query: SessionCountQuery) -> bool:
    """Whether a count keeps hidden sessions: by default, and always in the archived-only recovery view."""
    return query.include_hidden or query.archived_only


def count_sessions(repo: SQLiteV2SessionRepository, query: SessionCountQuery) -> int:
    hidden_ok = _hidden_counted(query)
    if query.min_message_count > 0:                     # a chain's message counts: the graph walks the catalog
        with repo._read() as conn:
            graph = Graph(conn, min_messages=query.min_message_count)
            superseded = _local_lineages(conn, graph)[0] if query.exclude_children else set()
        return sum(1 for n in graph.values()
                   if n.id not in superseded and (hidden_ok or not n["hidden"])
                   and _matches(graph, n, query, query.exclude_children))
    with repo._read() as conn:
        # Counted in SQL as legacy counts (O02): no catalog of nodes, no config decoded but those SQL cannot judge.
        graph = Graph.lazy(conn)
        superseded = _local_lineages(conn, graph)[0] if query.exclude_children else set()
        counted, unsure = _count_in_sql(conn, query, superseded)
        found = nodes(conn, unsure).values() if unsure else ()
        return counted + sum(1 for n in found if (hidden_ok or not n["hidden"])
                             and _matches(graph, n, query, query.exclude_children))


def count_by_source(repo: SQLiteV2SessionRepository, *, include_archived: bool, archived_only: bool,
                    exclude_children: bool) -> Mapping[str, int]:
    query = SessionCountQuery(include_archived=include_archived, archived_only=archived_only,
                              exclude_children=exclude_children)
    counts: dict[str, int] = {}
    with repo._read() as conn:
        graph = Graph(conn)
        superseded = _local_lineages(conn, graph)[0] if exclude_children else set()
    for node in graph.values():
        if node.id not in superseded and _matches(graph, node, query, exclude_children):
            source = node.source or "cli"
            counts[source] = counts.get(source, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def count_at_least(conn: Any, minimum: int) -> bool:
    if minimum <= 0:
        return True
    return int(conn.execute(_COUNT_AT_LEAST, (int(minimum),)).fetchone()[0]) >= minimum


def _recency(nodes_: Sequence[Node]) -> list[tuple[Optional[float], Node]]:
    pairs = [(n.last_active(), n) for n in nodes_]
    pairs.sort(key=lambda pair: (*recency_key(pair[0]), pair[1].started, pair[1].id), reverse=True)
    return pairs


def _recency_entries(repo: SQLiteV2SessionRepository, conn: Any,
                     pairs: Sequence[tuple[Optional[float], Node]]) -> tuple[SessionRecencyEntry, ...]:
    holder = record_source(repo._holder(), conn)
    rows = {row["id"]: row for row in read_rows(conn, [n.id for _, n in pairs], listed=True)}
    prompts = ListedPrompts(holder)
    out = tuple(SessionRecencyEntry(session=build_record(rows[n.id], resolve_pin=False, digests=listed_digests(rows[n.id]),
                                                         listed_prompt=prompts.of(listed_digests(rows[n.id])[0]),
                                                         loader=totals_loader(holder, rows[n.id])),
                                    last_active=last_active)
                for last_active, n in pairs if n.id in rows)
    load_now(holder, [entry.session for entry in out])
    return out


def search_sessions(repo: SQLiteV2SessionRepository, *, sources: Optional[Sequence[str]],
                    workspace_key: Optional[str], local_created_sources: Optional[Sequence[str]],
                    skip_launch_stubs: bool, window: SessionWindow) -> tuple[SessionRecencyEntry, ...]:
    with repo._read() as conn:
        minimum = 1 if skip_launch_stubs else 0
        graph = Graph.lazy(conn, min_messages=minimum) if window.limit is not None else Graph(conn, min_messages=minimum)

        def admit(n: Node) -> bool:
            return ((not sources or _source_matches(n, sources, local_created_sources))
                    and (not workspace_key or in_workspace(n, workspace_key)))

        def launched(rows: list[Node]) -> list[Node]:
            if not skip_launch_stubs:
                return rows
            empty = [n.id for n in rows if n["has_min"] != 1]
            turned = {r[0] for r in conn.execute(_TURNS_OF, (json.dumps(empty),)).fetchall()} if empty else set()
            return [n for n in rows if n["has_min"] == 1 or n.id in turned]
        if window.limit is not None:
            candidates = _stream(conn, graph, recent=True, want=window.offset + int(window.limit), admit=admit,
                                 refine=launched, min_messages=minimum, key=lambda n: n.last_active())
        else:
            candidates = launched([n for n in graph.values() if admit(n)])
        return _recency_entries(repo, conn, _window(_recency(candidates), window))


def list_gateway_sessions(repo: SQLiteV2SessionRepository, *, platform: Optional[str],
                          active_only: bool) -> tuple[SessionRecencyEntry, ...]:
    with repo._read() as conn:
        graph = Graph(conn)
        keyed = [n for n in graph.values() if n["session_key"] is not None]
        newest: dict[str, float] = {}
        for n in keyed:
            newest[n["session_key"]] = max(newest.get(n["session_key"], n.started), n.started)
        rows = [n for n in keyed if n.started == newest[n["session_key"]]
                and (not platform or ascii_lower(n.source) == ascii_lower(platform))
                and not (active_only and n.ended_at is not None)]
        return _recency_entries(repo, conn, _recency(rows))


def lifecycle_statuses(conn: Any, session_ids: Sequence[Any]) -> Mapping[SessionId, SessionLifecycleStatus]:
    wanted = [str(s) for s in session_ids if s]
    if not wanted:
        return {}
    found = {sid: (role, finish, bool(calls)) for sid, role, finish, calls in
             conn.execute(_LAST_ROWS, (json.dumps(list(dict.fromkeys(wanted))),)).fetchall()}
    out: dict[SessionId, SessionLifecycleStatus] = {}
    for sid in wanted:
        role, finish, calls = found.get(sid, (None, None, False))
        out[SessionId(sid)] = SessionLifecycleStatus.EMPTY if role is None else _classify(role, calls, finish)
    return out


def _classify(role: str, has_tool_calls: bool, finish_reason: Optional[str]) -> SessionLifecycleStatus:
    finish = (finish_reason or "").strip().lower()
    if finish in ERROR_FINISH_REASONS:
        return SessionLifecycleStatus.ERROR
    if finish == "interrupted":
        return SessionLifecycleStatus.INTERRUPTED
    normalized = (role or "").strip().lower()
    if normalized in {"user", "tool"} or (normalized == "assistant" and has_tool_calls):
        return SessionLifecycleStatus.INTERRUPTED
    return SessionLifecycleStatus.COMPLETE


def descendants(conn: Any, session_id: str) -> tuple[SessionEdge, ...]:
    """``session_id`` and every session reached over continuation edges: one recursive read of the linked rows, the
    continuation rule applied to their edges in memory."""
    graph = Graph.of(descendant_nodes(conn, session_id, _LINEAGE_CAP))
    if graph.get(session_id) is None:
        return ()
    seen = [session_id]
    for current in seen:
        if len(seen) >= _LINEAGE_CAP:
            break
        seen.extend(c for c in graph.kids(current)
                    if c not in seen and _continues_its_parent(graph, graph.by_id[c]))
    rows = sorted((graph.by_id[s] for s in seen), key=lambda n: (n.started, n.id))
    return tuple(SessionEdge(session_id=SessionId(n.id), parent_session_id=SessionId(p) if (p := n.parent_id) else None,
                             started_at=n.started) for n in rows)


def _continues_its_parent(graph: Graph, node: Node) -> bool:
    if node.source == "tool" or any(
            node.marker(key) for key in ("_branched_from", "_delegate_from", "_reset_from")):
        return False
    parent = graph.get(node.parent_id)
    key = node["session_key"]
    return not (parent is not None and key and parent["session_key"] == key and parent.end_reason in RESET_REASONS)


def list_recent_sessions(repo: SQLiteV2SessionRepository, query: RecentBrowseQuery) -> tuple[RecentSessionEntry, ...]:
    deadline = _clock() + query.timeout_seconds

    class _Late(Exception):
        """The deadline passed inside the read (raised as the timeout once the read is released)."""

    def check_deadline() -> None:
        if _clock() >= deadline:
            raise _Late

    try:
        return _recent(repo, query, deadline, check_deadline)
    except _Late:
        # Raised outside the store's error translation: the timeout is a TimeoutError, which it would recast.
        raise RecentBrowseTimeout(f"recent-session browse exceeded {query.timeout_seconds:g}s deadline") from None


@contextmanager
def _interrupted_at(conn: Any, deadline: float) -> Iterator[None]:
    """Interrupt any statement on ``conn`` still running at ``deadline`` (SQLite's progress handler on the
    connection's SQLite handle, ``_conn`` on either connection a read lends, checked every few thousand VM steps); the
    handler is removed on exit. A connection without that handle raises: the deadline is the browse's contract, so it
    is never skipped."""
    handle = getattr(conn, "_conn", None)
    if not isinstance(handle, sqlite3.Connection):
        raise TypeError(f"{type(conn).__name__} exposes no SQLite handle (_conn): the recent browse deadline cannot "
                        "be enforced")
    handle.set_progress_handler(lambda: 1 if _clock() >= deadline else 0, _DEADLINE_STEPS)
    try:
        yield
    finally:
        handle.set_progress_handler(None, 0)


def _recent(repo: SQLiteV2SessionRepository, query: RecentBrowseQuery, deadline: float,
            check_deadline: Callable[[], None]) -> tuple[RecentSessionEntry, ...]:
    with repo._read() as conn, _interrupted_at(conn, deadline):
        try:
            return _recent_in(repo, conn, query, check_deadline)
        except sqlite3.OperationalError:
            check_deadline()                    # an interrupted statement is the deadline
            raise


def _scoped(conn: Any, query: RecentBrowseQuery, ids: Sequence[str]) -> set[str]:
    """The ids of ``ids`` the browse's sender scope admits, judged on each session's stored origin (every id when the
    browse has none)."""
    scope = query.sender_scope
    if scope is None:
        return set(ids)
    wanted = list(dict.fromkeys(ids))
    rows = conn.execute(_SCOPE_CELLS, (json.dumps(wanted),)).fetchall() if wanted else []
    return {sid for sid, source, user_id, chat_id, chat_type in rows if scope.admits(source, user_id, chat_id, chat_type)}


def _recent_in(repo: SQLiteV2SessionRepository, conn: Any, query: RecentBrowseQuery,
               check_deadline: Callable[[], None]) -> tuple[RecentSessionEntry, ...]:
    check_deadline()
    if query.sender_scope is not None and not query.sender_scope.user_id:
        return ()                                       # a blank sender admits no session
    # RecentBrowseQuery.__post_init__ sets both limits.
    candidate_limit, lineage_limit = cast(int, query.candidate_limit), cast(int, query.lineage_limit)
    graph = Graph.lazy(conn)
    # A sender scope holds on each candidate (``refine``: one read per batch) and on the shown tip.
    def refine(batch: list[Node]) -> list[Node]:
        admitted = _scoped(conn, query, [n.id for n in batch])
        return [n for n in batch if n.id in admitted]
    # Walked by the rank key itself, so the candidates are settled once ``candidate_limit`` admitted nodes key above
    # the walk's floor; their compression components are then read in one statement for the lineage walks below.
    candidates = _stream(conn, graph, recent=True, want=candidate_limit, activity=True, archived=False,
                         hidden=False, exclude_delegates=True, exclude_sources=tuple(query.exclude_sources), admit=lambda n: (
        not n.archived and not n["hidden"] and n.config.get("_delegate_from") is None
        and n.source not in query.exclude_sources), key=lambda n: n.activity_or_start(),
        refine=None if query.sender_scope is None else refine)
    candidates.sort(key=lambda n: (n.activity_or_start(), n.started, n.id), reverse=True)
    candidates = candidates[:candidate_limit]
    graph.prefetch_components(n.id for n in candidates)
    check_deadline()
    ancestors = _bounded_walk([n.id for n in candidates],
                              lambda s: [p] if (p := graph.continued_parent(graph.get(s))) else [],
                              lineage_limit)
    roots = [s for s in ancestors if graph.continued_parent(graph.get(s)) is None]

    def continuations(sid: str) -> list[str]:
        node = graph.get(sid)
        if node is None or node.end_reason != END_REASON_COMPRESSION:
            return []
        return [c for c in graph.continuation_kids(sid) if graph.continued_parent(graph.by_id[c]) == sid]
    chain = _bounded_walk(roots, continuations, lineage_limit)
    check_deadline()
    tips_by_root: dict[str, list[str]] = {}
    for sid, root_id in chain.items():
        if not continuations(sid):
            tips_by_root.setdefault(root_id, []).append(sid)
    ranked = []
    for root_id, tips in tips_by_root.items():
        if _is_listable_root(graph, graph.by_id[root_id]):
            last_active, tip = max(((graph.by_id[s].last_active(), s) for s in tips),
                                   key=lambda pair: (*recency_key(pair[0]), pair[1]))
            ranked.append((last_active, graph.by_id[root_id], graph.by_id[tip]))
    # The scope holds on the shown tip; an out-of-scope root lends neither its title nor its start.
    in_scope = _scoped(conn, query, [n.id for item in ranked for n in item[1:]])
    ranked = [item for item in ranked if item[2].id in in_scope]
    ranked.sort(key=lambda item: (*recency_key(item[0]), item[1].started, item[2].id), reverse=True)
    ranked = ranked[:query.limit]
    check_deadline()
    rows = {row["id"]: row for row in read_rows(conn, [tip.id for _, _, tip in ranked], listed=True)}
    counts = live_counts(conn, list(rows.values()))
    previews = _previews(conn, [tip.id for _, _, tip in ranked])
    holder = repo._holder()
    prompts = ListedPrompts(holder)
    out = []
    for last_active, root, tip in ranked:
        row = rows.get(tip.id)
        if row is None:
            continue
        digests = listed_digests(row)
        record = build_record(row, resolve_pin=False, loader=totals_loader(holder, row), known=counts.get(tip.id),
                              digests=digests, listed_prompt=prompts.of(digests[0]))
        out.append(RecentSessionEntry(
            session_id=record.session_id, source=record.source, model=record.model,
            title=record.title if record.title is not None or root.id not in in_scope else root["title"],
            started_at=(root if root.id in in_scope else tip).started,
            ended_at=record.ended_at, end_reason=record.end_reason, message_count=record.message_count,
            tool_call_count=record.tool_call_count, last_active=last_active, preview=previews.get(tip.id, ""),
            lineage_root_id=SessionId(root.id) if root.id != tip.id else None, unread=False))
    return tuple(out)


def _is_listable_root(graph: Graph, node: Node) -> bool:
    if node.archived or node["hidden"] or node.config.get("_delegate_from") is not None:
        return False
    if node.parent_id is None or node.marker("_branched_from") or node.marker("_reset_from"):
        return True
    parent = graph.get(node.parent_id)
    return bool(parent is not None and parent.end_reason in BOUNDARY_END_REASONS and node["session_key"]
                and node["session_key"] == parent["session_key"])


def _bounded_walk(seeds: list[str], step: Callable[[str], list[str]], ceiling: int) -> dict[str, str]:
    reached: dict[str, str] = {}
    for seed in seeds:
        if len(reached) >= ceiling:
            break
        reached.setdefault(seed, seed)
    queue = list(reached)
    index = 0
    while index < len(queue) and len(reached) < ceiling:
        current = queue[index]
        index += 1
        for nxt in step(current):
            if nxt not in reached and len(reached) < ceiling:
                reached[nxt] = reached[current]
                queue.append(nxt)
    return reached


# ------------------------------------------------------------------ cron runs


def _cron_run(request_id: Any, job_id: Optional[str] = None) -> Optional[tuple[str, str]]:
    if not isinstance(request_id, str) or not request_id.startswith(_CRON_REQUEST_PREFIX):
        return None
    if job_id is None:
        rest = request_id[len(_CRON_REQUEST_PREFIX):]
        if rest.count(":") != 1:
            return None
        job_id, _, execution_id = rest.partition(":")
    else:
        prefix = f"{_CRON_REQUEST_PREFIX}{job_id}:"
        execution_id = request_id[len(prefix):] if request_id.startswith(prefix) else ""
    return (job_id, execution_id) if job_id and execution_id else None


def _policy_job(receipt_json: Optional[str]) -> Optional[str]:
    try:
        receipt = json.loads(receipt_json) if receipt_json else None
        request = (receipt.get("policy") or {}).get("request_json") if isinstance(receipt, dict) else None
        parsed = json.loads(request) if isinstance(request, str) else request
    except ValueError:
        return None
    job = (parsed.get("cron_job") or {}).get("id") if isinstance(parsed, dict) else None
    return job if isinstance(job, str) else None


def _prefix_range(prefix: str) -> tuple[str, str]:
    """The half-open key range of every key starting with ``prefix``."""
    return prefix, prefix[:-1] + chr(ord(prefix[-1]) + 1)


def list_cron_job_runs(repo: SQLiteV2SessionRepository, job_id: str, window: SessionWindow) -> tuple[CronRunEntry, ...]:
    """One job's run sessions, newest first: the pre-unified ``cron_<job>_<stamp>`` id range plus the sessions the
    scheduler admitted under the job's ``cron:<job>:`` request range, both reads bounded by this job's runs."""
    with repo._read() as conn:
        legacy = [r[0] for r in conn.execute(_CRON_LEGACY_IDS, _prefix_range(f"cron_{job_id}_")).fetchall()
                  if _is_legacy_cron_run(r[0], job_id)]
        turns: dict[str, list[tuple[int, str]]] = {}
        for session_id, request_id, ordinal in conn.execute(_CRON_TURNS, (
                *_prefix_range(f"{_CRON_REQUEST_PREFIX}{job_id}:"), CRON_PRINCIPAL_ID)).fetchall():
            turns.setdefault(session_id, []).append((int(ordinal), request_id))
        # A request id with more than one ':' after the prefix splits only by the job its stored policy names.
        ambiguous = [s for s, rows in turns.items() if any(_cron_run(r) is None for _, r in rows)]
        receipts = dict(conn.execute(_POLICY_RECEIPTS, (json.dumps(ambiguous),)).fetchall()) if ambiguous else {}
        executions: dict[str, Optional[str]] = {sid: None for sid in legacy}
        for session_id, rows in turns.items():
            for _ordinal, request_id in sorted(rows):
                run = _cron_run(request_id) or _cron_run(request_id, _policy_job(receipts.get(session_id)))
                if run is not None and run[0] == job_id:
                    executions[session_id] = run[1]
                    break
        found = nodes(conn, list(executions))
        runs = [(node, executions[sid]) for sid, node in found.items() if node.source == "cron"]
        runs.sort(key=lambda item: (item[0].started, item[0].id), reverse=True)
        picked = _window(runs, window)
        entries = _entries(repo, conn, Graph.of(found), [_Pick(n, n.id) for n, _ in picked], branches=False)
    by_id = {str(e.session.session_id): e for e in entries}
    return tuple(CronRunEntry(entry=by_id[n.id], cron_job_id=job_id, cron_execution_id=execution)
                 for n, execution in picked if n.id in by_id)


def _is_legacy_cron_run(session_id: str, job_id: str) -> bool:
    prefix = f"cron_{job_id}_"
    return session_id.startswith(prefix) and _LEGACY_CRON_STAMP.fullmatch(session_id[len(prefix):]) is not None


def cron_run_identity(repo: SQLiteV2SessionRepository, session_id: str) -> Optional[CronRunIdentity]:
    match = _LEGACY_CRON_RUN_ID.match(session_id or "")
    if match:
        return CronRunIdentity(cron_job_id=match.group(1), cron_execution_id=None)
    with repo._read() as conn:
        receipts = dict(conn.execute(_POLICY_RECEIPTS, (json.dumps([session_id]),)).fetchall())
        first = conn.execute(_SESSION_TURNS, (session_id, CRON_PRINCIPAL_ID)).fetchone()
    run = None if first is None else (_cron_run(first[0]) or _cron_run(first[0], _policy_job(receipts.get(session_id))))
    return None if run is None else CronRunIdentity(cron_job_id=run[0], cron_execution_id=run[1])


# ------------------------------------------------------------------ facets


def list_skill_scaffolded_sessions(repo: SQLiteV2SessionRepository, *, limit: int) -> tuple[SkillScaffoldedSession, ...]:
    heads = (ascii_lower(SKILL_SCAFFOLD_PREFIX), ascii_lower(AUTO_LOAD_SCAFFOLD_PREFIX))
    with repo._read() as conn:
        graph = Graph(conn)
        titled = [n for n in graph.values() if n["title"] is not None]
        texts = dict(conn.execute(_FIRST_USER_TEXTS, (json.dumps([n.id for n in titled]),)).fetchall()) if titled \
            else {}
    matches = [(n, texts[n.id]) for n in titled
               if isinstance(texts.get(n.id), str) and ascii_lower(texts[n.id]).startswith(heads)]
    matches.sort(key=lambda item: (item[0].started, item[0].id), reverse=True)
    return tuple(SkillScaffoldedSession(session_id=SessionId(n.id), title=n["title"], content=content)
                 for n, content in (matches[:limit] if limit >= 0 else matches))


def list_unlinked_telegram_sessions(repo: SQLiteV2SessionRepository, *, user_id: str, profile_name: Optional[str],
                                    limit: int) -> tuple[SessionFacetEntry, ...]:
    profile = ((repo.store_owner() if profile_name is None else profile_name) or "").strip() or "default"
    with repo._read() as conn:
        graph = Graph(conn)
        scoped = bool(conn.execute(_TOPIC_MODES, (TOPIC_SCHEMA_META_KEY,)).fetchone()[0])
        rows = [n for n in graph.values() if n.source == "telegram" and n["user_id"] == str(user_id)]
        if scoped:
            bound = {r[0] for r in conn.execute(_TOPIC_BOUND, (json.dumps([n.id for n in rows]),)).fetchall()}
            rows = [n for n in rows if ((n["profile_name"] or "").strip(" ") or "default") == profile
                    and n.id not in bound]
        pairs = _recency(rows)[:max(limit, 0)]
        recency = _recency_entries(repo, conn, pairs)
        previews = _previews(conn, [n.id for _, n in pairs])
    return tuple(SessionFacetEntry(session=e.session, last_active=e.last_active,
                                   preview=previews.get(str(e.session.session_id), "")) for e in recency)


def distinct_session_cwds(repo: SQLiteV2SessionRepository, *, include_archived: bool) -> tuple[SessionCwdUsage, ...]:
    groups: dict[str, list[float]] = {}
    with repo._read() as conn:
        for node in Graph(conn).values():
            cwd = node["cwd"]
            if cwd is None or not str(cwd).strip(" ") or (node.archived and not include_archived):
                continue
            stamp = node.ended_at if node.ended_at is not None else node.started
            groups.setdefault(str(cwd), []).append(float(stamp))
    return tuple(SessionCwdUsage(cwd=cwd, sessions=len(stamps), last_active=max(stamps))
                 for cwd, stamps in sorted(groups.items()))


def live_listing_facts(repo: SQLiteV2SessionRepository, session_ids: Sequence[Any]) -> LiveListingFacts:
    wanted = [str(s) for s in dict.fromkeys(session_ids) if s]
    if not wanted:
        return LiveListingFacts(rows={}, pending={})
    holder = repo._holder()
    with repo._read() as conn:
        found = {row["id"]: row for row in read_rows(conn, wanted)}
        receipts = dict(conn.execute(_POLICY_RECEIPTS, (json.dumps(list(found)),)).fetchall()) if found else {}
        targets = {}
        for sid, text in receipts.items():
            try:
                entry = (json.loads(text).get("entry") or {}).get("session_id")
            except (ValueError, AttributeError):
                entry = None
            if isinstance(entry, str):
                targets[sid] = entry
        target_rows = {row["id"]: row for row in read_rows(conn, list(set(targets.values())))}
        live = conn.execute(_LIVE_TURNS, (json.dumps(wanted),)).fetchall()
        counts = live_counts(conn, list(found.values()))
    rows = {}
    for sid, row in found.items():
        record = build_record(row, resolve_pin=False, loader=totals_loader(holder, row), known=counts.get(sid))
        target = target_rows.get(targets.get(sid, ""))
        rows[SessionId(sid)] = LiveListingRow(
            id=record.session_id, source=record.source, title=record.title, started_at=record.started_at,
            ended_at=record.ended_at, message_count=record.message_count, model=record.model, hidden=record.hidden,
            archived=record.archived, runtime_revision=record.runtime_revision,
            runtime_generation=record.runtime_generation,
            target_ended_at=target.effective_end[0] if target is not None else None)
    pending: dict[SessionId, list[PendingAdmissionRef]] = {}
    for sid, admission_id, ordinal, status, started_at in live:
        pending.setdefault(SessionId(sid), []).append(PendingAdmissionRef(
            admission_id=str(admission_id), seq=int(ordinal), status=str(status), started_at=started_at))
    return LiveListingFacts(rows=rows, pending={sid: tuple(refs) for sid, refs in pending.items()})


def picker_session_facts(repo: SQLiteV2SessionRepository, root_ids: Sequence[Any], segment_ids: Sequence[Any],
                         reply_ids: Sequence[Any]) -> PickerFacts:
    wanted = [str(s) for s in dict.fromkeys([*root_ids, *segment_ids]) if s]
    replies = [str(s) for s in dict.fromkeys(reply_ids) if s]
    with repo._read() as conn:
        found = nodes(conn, wanted)
        segments = [str(s) for s in segment_ids if str(s) in found]
        previews = _previews(conn, segments)
        texts = dict(conn.execute(_LAST_REPLIES, (json.dumps(replies),)).fetchall()) if replies else {}
    return PickerFacts(
        roots={SessionId(s): PickerRoot(cwd=found[str(s)]["cwd"], git_repo_root=found[str(s)]["git_repo_root"])
               for s in root_ids if str(s) in found},
        segments={SessionId(s): PickerSegment(preview=previews.get(s, ""), git_branch=found[s]["git_branch"],
                                              pinned=bool(found[s]["pinned"]), last_active=found[s].last_active(),
                                              unread=found[s].unread(), last_read_at=found[s]["last_read_at"])
                  for s in segments},
        last_replies={SessionId(s): _shown_reply(texts.get(s)) for s in replies})


def _shown_reply(replies_json: Optional[str]) -> Optional[str]:
    """The newest reply whose display projection shows text, shaped as a preview; None when none does. A reply's
    stored tool calls ride along: a tool-calling row is live work, never a reworded handoff."""
    from session_rules.turns import flatten_message_text, project_compaction_message_for_display

    for fmt, text, summary, calls in json.loads(replies_json) if replies_json else ():
        content: Any = text
        if fmt == "json":
            try:
                content = json.loads(text)
            except ValueError:
                pass
        shown = project_compaction_message_for_display(
            {"role": "assistant", "content": content, "_compressed_summary": bool(summary),
             "tool_calls": [{}] if calls else []})
        preview = shape_preview(flatten_message_text(shown["content"])) if shown is not None else ""
        if preview:
            return preview
    return None


def recent_config_key_ids(conn: Any, key: str, limit: int) -> list[str]:
    """The ``limit`` newest live rows whose effective config carries ``key`` at its top level, newest first."""
    path = '$."' + key + '"'
    statement = _CONFIG_KEY_IDS_SIDECARS if key in SIDECAR_CONFIG_KEYS else _CONFIG_KEY_IDS
    return [row[0] for row in conn.execute(statement, (path, int(limit))).fetchall()]


def first_session_started_at(conn: Any) -> Optional[float]:
    value = conn.execute(_FIRST_STARTED).fetchone()[0]
    return None if value is None else float(value)


def longest_session_id(conn: Any) -> Optional[SessionId]:
    row = conn.execute(_LONGEST).fetchone()
    return None if row is None else SessionId(row[0])


def resolve_id(conn: Any, id_or_prefix: str) -> Optional[SessionId]:
    exact = read_rows(conn, [id_or_prefix])
    if exact:
        return SessionId(id_or_prefix)
    matches = [r[0] for r in conn.execute(_RESOLVE_PREFIX, (id_or_prefix, id_or_prefix + "\U0010ffff")).fetchall()]
    if not matches:
        matches = [r[0] for r in conn.execute(_RESOLVE_FOLDED, (_like_escape(ascii_lower(id_or_prefix)) + "%",))]
    return SessionId(matches[0]) if len(matches) == 1 else None


def numbered_titles(conn: Any, base: str) -> list[tuple[str, str, float]]:
    """``(id, title, started)`` of every row titled ``"<base> #..."`` (ASCII case folded)."""
    prefix = base + " #"
    pattern, ranges = _like_escape(ascii_lower(prefix)) + "%", _case_ranges(prefix)
    if ranges is None:
        rows = conn.execute(_NUMBERED_FOLDED, (pattern,)).fetchall()
    else:
        rows = conn.execute(_NUMBERED, (pattern, json.dumps(ranges))).fetchall()
    return [(str(sid), str(title), float(started)) for sid, title, started in rows]


def _successor(head: str) -> Optional[str]:
    """The least string above every string that starts with ``head`` (``head`` with its last code point that is not
    the maximum incremented, the maximum ones after it dropped), None when every code point is the maximum."""
    stem = head.rstrip("\U0010ffff")
    if not stem:
        return None
    nxt = ord(stem[-1]) + 1
    return stem[:-1] + chr(0xE000 if 0xD800 <= nxt < 0xE000 else nxt)


def _case_ranges(prefix: str) -> Optional[list[list[str]]]:
    """``[lo, hi)`` title ranges holding every title that starts with an ASCII-case spelling of ``prefix`` (as the
    folded LIKE admits): one range per spelling of the prefix's longest head with at most :data:`_TITLE_SPELLINGS`
    spellings (the LIKE checks the rest); None when a head has no successor (the caller reads the folded pass)."""
    heads = [""]
    for char in prefix:
        cases = sorted({char.upper(), char.lower()}) if char.isascii() and char.isalpha() else [char]
        if len(heads) * len(cases) > _TITLE_SPELLINGS:
            break
        heads = [head + case for head in heads for case in cases]
    ranges = []
    for head in heads:
        hi = _successor(head)
        if hi is None:
            return None
        ranges.append([head, hi])
    return ranges


def is_message_less(conn: Any, row: Row) -> bool:
    return bool(conn.execute(_MESSAGE_LESS, (row["sid"],)).fetchone()[0])


def delete_targets(conn: Any, session_id: str) -> tuple[SessionId, ...]:
    """What ``delete`` would remove: the session, its local lineage (sorted), its recursive delegate children."""
    graph = Graph(conn)
    if session_id not in graph:
        return ()
    _superseded, heads = _local_lineages(conn, graph)
    lineage = next((list(v) for v in heads.values() if session_id in v), [session_id])
    local = sorted(s for s in dict.fromkeys(lineage) if s in graph and s != session_id)
    delegates = delegate_children(graph, [session_id, *local])
    return tuple(SessionId(s) for s in [session_id, *local, *sorted(d for d in delegates if d not in local)])


def is_empty_candidate(conn: Any, session_id: str) -> bool:
    found = read_rows(conn, [session_id])
    if not found or found[0]["title"] is not None:
        return False
    row = found[0]
    # The third cell is the constant the alias probe it replaced always returned on a store without aliases.
    messageless, childless, _always = conn.execute(_EMPTY_FACTS, (row["sid"],)).fetchone()
    return bool(messageless and childless)


def count_empty(conn: Any) -> int:
    graph = Graph(conn, min_messages=1)
    pinned = {n.id for n in graph.values() if n["pinned"]}
    kept = set(pinned)
    for sid in pinned:
        kept.update(graph.chain_members(sid))
    empty = [n.id for n in graph.values() if n.id not in kept and n.ended_at is not None and not n.archived
             and not n["has_min"] and not is_voice_chat(n)]
    # The sweep deletes only a chat that stores no message, so one whose messages were all undone is not counted.
    return int(conn.execute(_STORED_NONE, (json.dumps(empty),)).fetchone()[0]) if empty else 0


def rows_matching(conn: Any, predicate: Callable[[Node], bool]) -> list[Row]:
    """The full rows of every node ``predicate`` admits (one catalog read, one row read)."""
    return read_rows(conn, [n.id for n in Graph(conn).values() if predicate(n)])


# ------------------------------------------------------------------ the Bots roster


def roster_sessions(repo: SQLiteV2SessionRepository, *, owner_user_id: Optional[str],
                    owner: OwnerRule | None) -> RosterSessions:
    held = getattr(repo._store, "_held", None)
    if held is not None and held.closed:
        raise PermanentStoreError("the store was closed under this handle")
    operator = owner_user_id is None
    with repo._read() as conn:
        graph = Graph(conn)

        def local_chat(node: Node) -> bool:
            return ascii_lower(node["chat_id"] or "").startswith(LOCAL_CHAT_PREFIX)

        canonical = next((n for n in graph.values() if n["title"] == CANONICAL_BOT_CHAT_TITLE and local_chat(n)), None)
        canonical_ok = canonical is not None and not canonical.archived and (
            operator or same_owner(canonical["user_id"], owner_user_id, owner))
        visible = [n for n in graph.values()
                   if (operator or n["user_id"] == owner_user_id) and local_chat(n) and not n.archived
                   and not n["hidden"] and n.source not in INTERNAL_LISTING_SOURCES]
        latest = max(visible, key=lambda n: n.activity_or_start(), default=None)
        workers = [n for n in graph.values() if n.source in INTERNAL_LISTING_SOURCES and not n.archived
                   and not n["hidden"]]
        worker = max(workers, key=lambda n: n.activity_or_start(), default=None)
        roots = [n for n in (canonical if canonical_ok else None, latest) if n is not None]
        tips = {n.id: graph.forward_chain(n.id)[-1] for n in roots}
        # The canonical Bot Chat lists its head: the FIFO owning the turn (the receipt proves membership; the title
        # only selects a member) and that owner's current transcript.
        head_root: Optional[Node] = None
        canonical_earlier: tuple[SessionId, ...] = ()
        if canonical_ok and canonical is not None:
            from ..authority._bindings_lineage import earlier_chat_segments, lineage_owner
            from .lineage import current_segments_in

            head = BotChatHead.resolve(SessionId(canonical.id), lambda sid: SessionId(lineage_owner(conn, str(sid))),
                                       lambda ids: current_segments_in(conn, [str(i) for i in ids]))
            head_root = graph.get(str(head.owner)) or canonical
            tips[canonical.id] = str(head.tip)
            canonical_earlier = tuple(SessionId(s) for s in earlier_chat_segments(conn, head_root.id, str(head.tip)))
        tip_ids = list(dict.fromkeys(tips.values()))
        lines = dict(conn.execute(_LAST_LINES, (json.dumps(tip_ids),)).fetchall()) if tip_ids else {}
        tip_rows = {row["id"]: row for row in read_rows(conn, tip_ids)}
    holder = repo._holder()

    def summary_of(listed: Node) -> RosterSession:
        tip_id = tips[listed.id]
        root = head_root if listed is canonical and head_root is not None else listed
        target = graph.get(tip_id) or root
        text = " ".join(str(lines.get(tip_id) or "").split())
        row = tip_rows.get(tip_id)
        count = build_record(row, loader=totals_loader(holder, row)).message_count if row is not None else 0
        title = (BotChatHead.display_title(root["title"], root.end_reason, target["title"])
                 if listed is canonical else target["title"] or "")
        return RosterSession(id=SessionId(root.id), resolved_id=SessionId(tip_id), title=title,
                             root_title=root["title"] or "", preview=text[:80] + "..." if len(text) > 80 else text,
                             started_at=target.started, last_active=target.activity_or_start(), message_count=count,
                             earlier_ids=canonical_earlier if listed is canonical else ())

    canonical_session = summary_of(canonical) if canonical_ok and canonical is not None else None
    last_session = None
    if latest is not None:
        last_session = canonical_session if canonical_session is not None and canonical is latest \
            else summary_of(latest)
    return RosterSessions(
        canonical_session=canonical_session, last_session=last_session,
        worker_session=None if worker is None else RosterWorker(
            id=SessionId(worker.id), source=worker.source.strip().lower(), title=worker["title"] or "",
            last_active=worker.activity_or_start()))
