"""The SQL fragments, builders and statement helpers the store functions share."""


from __future__ import annotations

import json
from typing import Optional

from persistence.conversation.messages import CONTENT_REFUSED_DISPLAY_KIND, QUEUED_PROMPT_METADATA_KEY
from persistence.conversation.search import SenderScope
from persistence.sqlite._schema_ddl import (
    READER_OPTIONAL_COLUMNS, _BRANCH_CHILD_SQL, _RESET_CHILD_SQL, _non_continuation_child_sql, _sql_json_extract, _sql_literal,
)
from persistence.sqlite.conversation._store.rules import (
    AUTO_LOAD_SCAFFOLD_SQL_LIKE, EPOCH_MAX, EPOCH_MIN, SKILL_SCAFFOLD_SQL_LIKE,
)
from session_rules.reference_labels import PATH_REFERENCE_STARTS
from session_rules.turns import (
    LEGACY_SUMMARY_PREFIX, SKILL_EXCERPT_JOINT, SUMMARY_PREFIX, _HISTORICAL_SUMMARY_PREFIXES, _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER, _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER,
)
from session_rules.typed_ask import JOB_PROMPT


# Session preview = head of the first user message (shown when a session has no title).  A /skill invocation
# embeds the whole skill body, so scaffolded rows take a wider excerpt (whole message under budget, else head +
# tail where the typed instruction lands) and ``_shape_preview`` recovers the typed command from it.
# A request compaction re-states opens with the replay frame, which ``_shape_preview`` drops: read past it.
_PREVIEW_HEAD_CHARS = 64 + len(_INFLIGHT_TASK_REPLAY_HEADER)


_PREVIEW_SCAFFOLD_WINDOW = 400


# A dropped file puts its whole path ahead of the typed words, and ``_shape_preview`` drops it: read past several.
_PREVIEW_REFERENCE_WINDOW = 4000


def sender_scope_sql(scope: Optional[SenderScope], alias: str = "s") -> tuple[str, list]:
    """``SenderScope`` as a predicate on the sessions row ``alias`` (same rule as ``SenderScope.admits``); ``None``
    matches every row. A blank scope ``user_id`` matches nothing; a row with no stored ``user_id`` never equals one."""
    if scope is None:
        return "1", []
    if not scope.user_id:
        return "0", []
    dm = f" OR {alias}.chat_type = 'dm'" if scope.include_dms else ""
    return (f"({alias}.source = ? AND {alias}.user_id = ? AND ({alias}.chat_id = ?{dm}))",
            [scope.source, scope.user_id, scope.chat_id])


def escape_like(text: str) -> str:
    """Escape LIKE wildcards (``%``, ``_``) so derived text matches literally; pair with ``ESCAPE '\\'``.
    ``_`` is common in branch names/titles/paths and a substring match must not silently widen."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_PREVIEW_CONTENT_SQL = "REPLACE(REPLACE(m.content, X'0A', ' '), X'0D', ' ')"


# User-invoked and gateway auto-load scaffolds both get the head+tail excerpt window:
# the typed request sits at the tail (auto-load) or behind the instruction marker.
# No LIKE wildcards in either prefix, so no ESCAPE clause is needed.
_PREVIEW_SCAFFOLDED_SQL = (
    f"(m.content LIKE '{SKILL_SCAFFOLD_SQL_LIKE}'"
    f" OR m.content LIKE '{AUTO_LOAD_SCAFFOLD_SQL_LIKE}')")


_SQL_WHITESPACE = "CHAR(9) || CHAR(10) || CHAR(13) || CHAR(32)"


def _sql_ltrim_whitespace(expression: str) -> str:
    return f"LTRIM({expression}, {_SQL_WHITESPACE})"


def _sql_trim_whitespace(expression: str) -> str:
    return f"TRIM({expression}, {_SQL_WHITESPACE})"


def _sql_starts_with(expression: str, prefixes: tuple[str, ...]) -> str:
    trimmed = _sql_ltrim_whitespace(expression)
    return "(" + " OR ".join(f"SUBSTR({trimmed}, 1, {len(p)}) = {_sql_literal(p)}" for p in prefixes) + ")"


def _sql_boundary(marker: str) -> str:
    """*marker* as the boundary ``session_rules.summary_markers`` reads: behind a blank line, so a quote stays data."""
    return f"CHAR(10) || CHAR(10) || {_sql_literal(marker)}"


def _sql_after_marker(marker: str) -> str:
    """``m.content`` after the first boundary *marker*."""
    return f"SUBSTR(m.content, INSTR(m.content, {_sql_boundary(marker)}) + {len(marker) + 2})"


# Match the opening sentence of every prefix ever stored ("... into the summary below"), so a message that merely
# starts with the bracketed label is not a compaction carrier and a reworded prefix keeps older rows hidden.
_PREVIEW_SUMMARY_PREFIXES = (
    *dict.fromkeys(prefix.partition(" below")[0] + " below" for prefix in (SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES)),
    LEGACY_SUMMARY_PREFIX,
)


_PREVIEW_STANDALONE_SUMMARY_SQL = _sql_starts_with("m.content", _PREVIEW_SUMMARY_PREFIXES)


_PREVIEW_MERGED_AFTER_SQL = _sql_after_marker(_MERGED_SUMMARY_DELIMITER)


_PREVIEW_MERGED_SUMMARY_SQL = (f"(INSTR(m.content, {_sql_boundary(_MERGED_SUMMARY_DELIMITER)}) > 0"
    f" AND {_sql_starts_with(_PREVIEW_MERGED_AFTER_SQL, _PREVIEW_SUMMARY_PREFIXES)})")


_PREVIEW_MERGED_PRIOR_SQL = _sql_trim_whitespace(
    f"SUBSTR(m.content, 1, INSTR(m.content, {_sql_boundary(_MERGED_SUMMARY_DELIMITER)}) - 1)")


_PREVIEW_MERGED_PRIOR_LTRIMMED_SQL = _sql_ltrim_whitespace(_PREVIEW_MERGED_PRIOR_SQL)


_PREVIEW_MERGED_PRIOR_UNWRAPPED_SQL = (f"CASE WHEN SUBSTR({_PREVIEW_MERGED_PRIOR_LTRIMMED_SQL}, 1,"
    f" {len(_MERGED_PRIOR_CONTEXT_HEADER)}) = {_sql_literal(_MERGED_PRIOR_CONTEXT_HEADER)}"
    f" THEN {_sql_ltrim_whitespace(f'SUBSTR({_PREVIEW_MERGED_PRIOR_LTRIMMED_SQL}, {len(_MERGED_PRIOR_CONTEXT_HEADER) + 1})')}"
    f" ELSE {_PREVIEW_MERGED_PRIOR_SQL} END")


_PREVIEW_FORCE_USER_REMAINDER_SQL = _sql_after_marker(_SUMMARY_END_MARKER)


# Pure compaction rows are ineligible; force-user-leading and merged carriers only when authentic content survives.
# A display_kind="hidden" row is model-facing scaffolding the gateway never paints; the preview must not paint it either.
_PREVIEW_ELIGIBLE_SQL = (f"(COALESCE(m.display_kind, '') <> 'hidden'"
    f" AND ((NOT {_PREVIEW_STANDALONE_SUMMARY_SQL} AND NOT {_PREVIEW_MERGED_SUMMARY_SQL})"
    f" OR ({_PREVIEW_STANDALONE_SUMMARY_SQL} AND INSTR(m.content, {_sql_boundary(_SUMMARY_END_MARKER)}) > 0"
    f" AND LENGTH({_sql_trim_whitespace(_PREVIEW_FORCE_USER_REMAINDER_SQL)}) > 0)"
    f" OR ({_PREVIEW_MERGED_SUMMARY_SQL}"
    f" AND LENGTH({_sql_trim_whitespace(_PREVIEW_MERGED_PRIOR_UNWRAPPED_SQL)}) > 0)))")


_PREVIEW_NEAR_REFERENCE_SQL = "(" + " OR ".join(
    f"INSTR(SUBSTR(m.content, 1, {_PREVIEW_HEAD_CHARS}), {_sql_literal(start)}) > 0" for start in PATH_REFERENCE_STARTS) + ")"


# ``_preview_raw`` SELECT for every listing query (scaffolded rows: head + tail around SKILL_EXCERPT_JOINT).
_PREVIEW_RAW_SELECT = (
    f"CASE WHEN {_PREVIEW_STANDALONE_SUMMARY_SQL} THEN {_PREVIEW_FORCE_USER_REMAINDER_SQL}"
    f" WHEN {_PREVIEW_MERGED_SUMMARY_SQL} THEN {_PREVIEW_MERGED_PRIOR_UNWRAPPED_SQL}"
    f" WHEN {_PREVIEW_SCAFFOLDED_SQL} AND LENGTH(m.content) > {_PREVIEW_SCAFFOLD_WINDOW * 2}"
    f" THEN SUBSTR({_PREVIEW_CONTENT_SQL}, 1, {_PREVIEW_SCAFFOLD_WINDOW}) || '{SKILL_EXCERPT_JOINT}'"
    f" || SUBSTR({_PREVIEW_CONTENT_SQL}, -{_PREVIEW_SCAFFOLD_WINDOW})"
    f" WHEN {_PREVIEW_SCAFFOLDED_SQL} THEN SUBSTR({_PREVIEW_CONTENT_SQL}, 1, {_PREVIEW_SCAFFOLD_WINDOW * 2})"
    f" WHEN {_PREVIEW_NEAR_REFERENCE_SQL}"
    f" THEN SUBSTR({_sql_ltrim_whitespace(_PREVIEW_CONTENT_SQL)}, 1, {_PREVIEW_REFERENCE_WINDOW})"
    f" ELSE SUBSTR({_sql_ltrim_whitespace(_PREVIEW_CONTENT_SQL)}, 1, {_PREVIEW_HEAD_CHARS}) END")


_PREVIEW_JOB_PROMPT_SQL = _sql_json_extract("m.display_metadata", f"$.{JOB_PROMPT}")


# A scheduled run's first row shows the job's own prompt, not the scheduler's instructions its content opens with.
_PREVIEW_ROW_SELECT = (
    f"CASE WHEN m.display_metadata IS NOT NULL AND {_PREVIEW_JOB_PROMPT_SQL} <> ''"
    f" AND NOT {_PREVIEW_STANDALONE_SUMMARY_SQL} AND NOT {_PREVIEW_MERGED_SUMMARY_SQL}"
    f" THEN SUBSTR({_PREVIEW_JOB_PROMPT_SQL}, 1, {_PREVIEW_REFERENCE_WINDOW}) ELSE {_PREVIEW_RAW_SELECT} END")


def _sql_preview_raw(session_id_expr: str = "s.id") -> str:
    """Correlated ``_preview_raw`` column: the first eligible user message of *session_id_expr*.
    ``INDEXED BY`` walks the session in timestamp order and stops at the first eligible row; with planner
    stats older than idx_messages_session_id, SQLite otherwise reads and sorts the whole session (#119403)."""
    return (f"COALESCE((SELECT {_PREVIEW_ROW_SELECT} FROM messages m INDEXED BY idx_messages_session"
        f" WHERE m.session_id = {session_id_expr} AND m.role = 'user' AND m.content IS NOT NULL"
        f" AND {_PREVIEW_ELIGIBLE_SQL} ORDER BY m.timestamp, m.id LIMIT 1), '') AS _preview_raw")


# Accidental end reasons recovery treats as resumable. superseded_by_resume = sentinel-parked runtime replaced
# by a fresh session.resume; startup_orphan_reap = dead-gateway sweep, same class as ws_orphan_reap but kept
# distinct for forensics.
_RECOVERABLE_END_REASONS = ("agent_close", "ws_orphan_reap", "superseded_by_resume", "startup_orphan_reap")


_RECOVERABLE_END_REASONS_SQL = ", ".join(f"'{reason}'" for reason in _RECOVERABLE_END_REASONS)



# A row a subagent created: the ``_delegate_from`` marker, or ``created_source`` (which the peer stamp never
# rewrites), unless the chat owns it (a /new continuation, or a row the user switched onto). The Python twin is
# ``gateway.session_lifecycle.is_delegate_child_row``; format with ``a`` = the sessions alias.
_DELEGATE_CHILD_SQL = (f"((COALESCE({_sql_json_extract('{a}.model_config', '$._delegate_from')}, '') <> ''"
    " OR COALESCE({a}.created_source, '') = 'subagent')"
    f" AND {_sql_json_extract('{a}.model_config', '$._reset_from')} IS NULL"
    f" AND {_sql_json_extract('{a}.model_config', '$._chat_adopted')} IS NULL)")


# A worker run's own segment, however an older row records it: ``created_source`` is unset on a row from
# before schema history 29 (nothing backfills it), and the peer stamp may have relabelled ``source``. A row a chat
# adopted is the chat's conversation: its continuation carries ``_chat_adopted``, its new workers do not.
_WORKER_PARENT_SQL = ("((COALESCE(parent.created_source, '') = 'subagent' OR COALESCE(parent.source, '') = 'subagent'"
    f" OR COALESCE({_sql_json_extract('parent.model_config', '$._delegate_from')}, '') <> '')"
    f" AND {_sql_json_extract('parent.model_config', '$._chat_adopted')} IS NULL)")
# A chat's continuation is never a row its subagent created; a worker's own segments continue each other
# (compression copies ``created_source`` from the parent, so a subagent parent's continuation is one too).
_CHAT_WORKER_EDGE_SQL = f"(NOT {_WORKER_PARENT_SQL} AND {_DELEGATE_CHILD_SQL.format(a='child')})"
_SUBAGENT_CHILD_CLAUSE = f"AND NOT {_CHAT_WORKER_EDGE_SQL}"

# Reopening must also protect ended continuations carrying inherited markers. The parent-relative
# filter rules out direct forks first; any remaining branch or delegate marker names an earlier row.
_PUBLISHED_CONTINUATION_SQL = f"""
    SELECT 1 FROM sessions parent JOIN sessions child ON child.parent_session_id = parent.id
    WHERE parent.id = ?
      {_non_continuation_child_sql('child.', 'parent.id')}
      AND (NOT {_CHAT_WORKER_EDGE_SQL}
           OR COALESCE({_sql_json_extract('child.model_config', '$._delegate_from')}, '') <> ''
           OR COALESCE({_sql_json_extract('child.model_config', '$._branched_from')}, '') <> '')
    LIMIT 1"""

# The resume walk (``resolve_resume_session_id``) joins no parent and has no compression gate, so the same rule reads
# the parent in a subquery: a subagent-created row continues only a worker segment that ended by compression.
_RESUME_SUBAGENT_CHILD_CLAUSE = (f"AND NOT ({_DELEGATE_CHILD_SQL.format(a='child')} AND NOT EXISTS ("
    "SELECT 1 FROM sessions parent WHERE parent.id = child.parent_session_id AND parent.end_reason = 'compression'"
    f" AND {_WORKER_PARENT_SQL}))")


# Picker-visible rows: roots + branch/reset children (not subagent runs or compression continuations).
_LISTABLE_CHILD_SQL = (f"(s.parent_session_id IS NULL OR {_BRANCH_CHILD_SQL.format(a='s')}"
    f" OR {_RESET_CHILD_SQL.format(a='s')})")


_SQL_IN_WINDOW = f"BETWEEN {EPOCH_MIN!r} AND {EPOCH_MAX!r}"


def _sql_in_window(expr: str) -> str:
    """*expr* when it is inside the ``coerce_epoch`` window, else NULL."""
    return f"(SELECT _win.v FROM (SELECT {expr} AS v) _win WHERE _win.v {_SQL_IN_WINDOW})"


def _sql_last_message_at(session_id_expr: str = "s.id") -> str:
    """Newest trusted message stamp, independent of maintenance heartbeats."""
    # Pinned for the same reason as _sql_preview_raw (#119403).
    return (f"(SELECT MAX(_act_m.timestamp) FROM messages _act_m INDEXED BY idx_messages_session"
            f" WHERE _act_m.session_id = {session_id_expr}"
            f" AND _act_m.timestamp {_SQL_IN_WINDOW})")


def _sql_freshest_of(activity: str, session_id_expr: str, started: str) -> str:
    """Freshest of *activity* and the latest message timestamp for *session_id_expr*, else *started*.
    Heartbeats are rate-limited (~60s) so ``last_activity_at`` can lag a newer message; never use it alone.
    Cells outside the ``coerce_epoch`` window (garbage doubles salvaged from a damaged page, TEXT) are
    skipped, fallback included, or one bad row pins the session's recency to ``5e+246`` (#91536); a
    session with no trusted cell at all is NULL."""
    msg_max = _sql_last_message_at(session_id_expr)
    return (f"COALESCE((SELECT MAX(_act_v.v) FROM (SELECT {activity} AS v UNION ALL SELECT {msg_max}) _act_v"
        f" WHERE _act_v.v {_SQL_IN_WINDOW}), {_sql_in_window(started)})")


def _sql_session_last_active(alias: str = "s") -> str:
    """Session recency expression for a ``sessions {alias}`` row."""
    return _sql_freshest_of(f"{alias}.last_activity_at", f"{alias}.id", f"{alias}.started_at")


def _sql_session_last_active_by_id(session_id_expr: str) -> str:
    """Same freshest-of expression keyed by a session-id SQL expression."""
    return _sql_freshest_of(
        f"(SELECT last_activity_at FROM sessions _act_s WHERE _act_s.id = {session_id_expr})", session_id_expr,
        f"(SELECT started_at FROM sessions _act_s WHERE _act_s.id = {session_id_expr})")


# Cap on user-controlled FTS5 query input before sanitizer processing.
MAX_FTS5_QUERY_CHARS = 2_048


# Row probes the message and compression functions share.
_ENDED_ROW_SQL = "SELECT ended_at, end_reason FROM sessions WHERE id = ?"


_COMPRESSION_LOCK_ROW_SQL = "SELECT holder, expires_at FROM compression_locks WHERE session_id = ?"


def _placeholders(items) -> str:
    """``?,?,?`` for one bound parameter per element of *items* (a sequence or an int count)."""
    return ",".join("?" for _ in range(items if isinstance(items, int) else len(items)))


# A first prompt is durable in ``session_admissions`` from admission on, while its transcript row lands
# only at turn start; a restart in between leaves the admission ``unknown`` and the session at 0
# messages. Only a session with neither messages nor an admission is an empty launch stub.
_NOT_A_LAUNCH_STUB_SQL = (
    "(s.message_count > 0 OR EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id = s.id))")


def launch_stub_filter_sql(db) -> str:
    """``sessions s`` predicate that drops empty launch stubs (the CLI crashed or a resume failed before
    the first turn). A read-only open does not migrate, so a store from before the runtime tables may
    lack ``session_admissions``; messages alone decide there."""
    if db._read_all("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'session_admissions'"):
        return _NOT_A_LAUNCH_STUB_SQL
    return "s.message_count > 0"


def _voice_chat_sql(model_config: str) -> str:
    """A voice-only chat's row (``_voice_chat``: a Desktop call the live voice answered itself, whose spoken lines
    are client display rows, never messages): a chat the user had, though it holds no message."""
    return f"({_sql_json_extract(model_config, '$._voice_chat')} IS 1)"


# The message floor counts the whole compression lineage: a root that rotated before its first
# message flushed is empty, but the thread it lists as (its tip) is not. Same continuation edge
# as the list CTE; the recursive walk only runs for compression-ended rows under the floor. A voice-only
# chat clears the ordinary one-message floor with none (a higher floor still needs its messages), and so
# does one whose only message is shown but kept from the model (refused, or stopped before its turn began).
_LINEAGE_MESSAGE_FLOOR_SQL = f"""(s.message_count >= ? OR (? <= 1 AND {_voice_chat_sql('s.model_config')})
    OR (? <= 1 AND s.message_count = 0 AND EXISTS (SELECT 1 FROM messages kept WHERE kept.session_id = s.id
        AND kept.compacted = 1 AND kept.display_kind = '{CONTENT_REFUSED_DISPLAY_KIND}'))
    OR (s.end_reason = 'compression' AND EXISTS (
    WITH RECURSIVE _lin(id) AS (
        SELECT s.id
        UNION
        SELECT child.id FROM _lin
        JOIN sessions parent ON parent.id = _lin.id
        JOIN sessions child ON child.parent_session_id = parent.id
        WHERE parent.end_reason = 'compression'
          AND {_sql_json_extract('child.model_config', '$._branched_from')} IS NULL
          AND {_sql_json_extract('child.model_config', '$._delegate_from')} IS NULL
          AND NOT ({_RESET_CHILD_SQL.format(a='child')})
          AND COALESCE(child.source, '') != 'tool'
    )
    SELECT 1 FROM _lin JOIN sessions _lin_s ON _lin_s.id = _lin.id WHERE _lin_s.message_count >= ?)))"""


def _message_floor_clause(minimum: int, end_reasons: tuple[str, ...],
                          draft_sources: tuple[str, ...], searched_id: str | None) -> tuple[str, list]:
    """Only the listed row can qualify for an exception to the lineage message floor."""
    if minimum <= 0:
        return "", []
    clauses = [_LINEAGE_MESSAGE_FLOOR_SQL]
    params: list[int | str] = [minimum] * 4
    if end_reasons:
        clauses.append(f"s.end_reason IN ({_placeholders(end_reasons)})")
        params.extend(end_reasons)
    if minimum == 1 and draft_sources:
        # An automatic title alone does not distinguish a draft from a launch stub.
        keep = "s.pinned = 1 OR s.title_source = 'user'"
        params.extend(draft_sources)
        if searched_id:
            keep += " OR lower(s.id) = ?"
            params.append(searched_id.strip().lower())
        clauses.append(f"(s.source IN ({_placeholders(draft_sources)}) AND ({keep}))")
    return (f"({' OR '.join(clauses)})" if len(clauses) > 1 else clauses[0]), params


def _source_match_clause(sources, local_created_sources=None) -> tuple[str, list]:
    """``sessions s`` source predicate. With ``local_created_sources``, a ``source='local'`` row
    matches only when ``created_source`` is one of those surfaces; the placeholder ``'unknown'``
    is not a surface and stays unmatched until an upsert stamps the real creator."""
    labels = list(sources or [])
    if not labels:
        return "", []
    surfaces = list(local_created_sources or ())
    if not surfaces:
        return f"s.source IN ({_placeholders(labels)})", labels
    non_local = [item for item in labels if item != "local"]
    local_sql = f"(s.source = 'local' AND s.created_source IN ({_placeholders(surfaces)}))"
    if not non_local:
        return local_sql, list(surfaces)
    return (
        f"(s.source IN ({_placeholders(non_local)}) OR {local_sql})",
        [*non_local, *surfaces],
    )


# Ids per ``IN (?,...)`` list: SQLite caps bound parameters at SQLITE_MAX_VARIABLE_NUMBER (999 on builds
# < 3.32, 32766 after); a bulk prune of a cron-heavy store bound tens of thousands of ids into one list and
# died with "too many SQL variables". Every IN-list over session ids goes through ``_id_chunks``.
_SQL_IN_CHUNK = 900


def _id_chunks(ids, size: int = _SQL_IN_CHUNK):
    """Yield *ids* (any iterable) as lists of at most *size* elements."""
    ids = list(ids)
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def _in_one_read(holder, read):
    """``read(conn)`` in one read transaction (inside a ``transcript_read_snapshot``: its transaction)."""
    def run(conn):
        began = not conn.in_transaction
        if began:
            conn.execute("BEGIN")
        try:
            return read(conn)
        finally:
            if began and conn.in_transaction:
                conn.execute("ROLLBACK")
    return holder._read_retrying_ioerr(run)


# Child ``c`` continues compression-ended ``p`` (same predicate as compression's child lookup).
_CONTINUATION_EDGE_SQL = "p.end_reason = 'compression'\n" + _non_continuation_child_sql("c.", "p.id")


# A pin covers the whole conversation, but a store can hold a pinned segment whose later
# continuations were published unpinned; those still belong to the pinned chat.
_PINNED_TAIL_SQL = ("WITH RECURSIVE tail(id) AS ("
                    " SELECT c.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id"
                    f" WHERE COALESCE(p.pinned, 0) = 1 AND {_CONTINUATION_EDGE_SQL}"
                    " UNION"
                    " SELECT c.id FROM tail t JOIN sessions p ON p.id = t.id JOIN sessions c ON c.parent_session_id = p.id"
                    f" WHERE {_CONTINUATION_EDGE_SQL}"
                    ") SELECT id FROM tail")


def _not_pinned_sql(alias: str = "s") -> str:
    """Predicate sparing pinned rows and the unpinned continuations a pinned segment covers: pinned is a
    durable keep flag, so every bulk prune, sweep and archive (``delete_empty_sessions`` too) applies it."""
    return f"COALESCE({alias}.pinned, 0) = 0 AND {alias}.id NOT IN ({_PINNED_TAIL_SQL})"


def absent_optional_columns(holder, table: str) -> frozenset[str]:
    """The ``READER_OPTIONAL_COLUMNS`` of ``table`` missing from the store of a read-only ``holder``. A writer
    reconciled its store on open and lacks none."""
    if not holder.read_only:
        return frozenset()
    live = holder._read_one("SELECT json_group_array(name) FROM pragma_table_info(?)", (table,))[0]
    return READER_OPTIONAL_COLUMNS.get(table, frozenset()) - set(json.loads(live))
