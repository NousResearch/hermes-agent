"""Opt-in SQL preview projection for long generic tool outputs (HADESK-352).

Initial transcript page loads (Desktop/Webapp) opt into ``tool_preview_chars``
so multi-megabyte ``terminal``/``read_file``/generic tool payloads are sliced
inside SQLite before crossing the C/Python boundary. Structured card tool
results (diffs, clarify, todos, generated images, delegate, connectors, MCP
setup, theme picker, setup steps, agent delivery, and plugin media) always stay
whole.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any, Mapping, Optional, Sequence

from persistence.conversation.messages import CONTENT_JSON_PREFIX, WHOLE_CARD_TOOL_NAMES

# Tool names that produce large generic text/log payloads unrelated to MEDIA: attachments.
# A non-generic tool followed in the same turn by an assistant message containing `MEDIA:`
# is kept whole so plugin media renderers can still find the producing tool call's metadata.
_GENERIC_LARGE_TEXT_TOOLS: tuple[str, ...] = (
    "terminal",
    "execute_code",
    "read_file",
    "search_files",
    "list_files",
    "web_extract",
    "browser_exec",
    "browser_snapshot",
    "skill_view",
    "session_search",
)

# Text body fields inside standard JSON tool envelopes (terminal, execute_code, read_file, etc.).
_JSON_BODY_KEYS: tuple[str, ...] = (
    "output",
    "stdout",
    "stderr",
    "content",
    "snapshot",
    "matches_text",
    "text",
    "markdown",
    "body",
)

# Small scalar metadata keys preserved when slicing a standard JSON tool envelope so Desktop
# keeps exit codes, error/success status, line counts, durations, and target labels accurate.
_JSON_SCALAR_KEYS: tuple[str, ...] = (
    "exit_code",
    "success",
    "ok",
    "status",
    "duration_s",
    "duration_seconds",
    "elapsed_s",
    "total_lines",
    "file_size",
    "total_count",
    "count",
    "truncated",
    "next_offset",
    "is_binary",
    "output_total_chars",
    "path",
    "file",
    "filepath",
    "url",
    "title",
    "command",
)

_DELIVERY_COMMAND_RE = re.compile(r"-p\s+.*chat.*-q\s+.*Message from", re.IGNORECASE | re.DOTALL)


def _sql_in_list(names: Sequence[str], *, named_prefix: Optional[str] = None) -> tuple[str, dict[str, Any] | list[Any]]:
    if named_prefix is not None:
        params: dict[str, Any] = {}
        placeholders: list[str] = []
        for idx, name in enumerate(names):
            key = f"{named_prefix}_{idx}"
            params[key] = name
            placeholders.append(f":{key}")
        return ", ".join(placeholders), params
    return ", ".join("?" for _ in names), list(names)


def _table_columns(conn) -> tuple[str, ...]:
    """Actual column list of ``messages`` on *conn* (works on both current and legacy DBs)."""
    return tuple(str(row[1]) for row in conn.execute("PRAGMA table_info(messages)").fetchall())


def _json_scalar_expr(col: str, key: str, max_str_expr: str) -> str:
    path = f"'$.{key}'"
    return (
        f"CASE json_type({col}, {path}) "
        f"WHEN 'true' THEN json('true') "
        f"WHEN 'false' THEN json('false') "
        f"WHEN 'integer' THEN json_extract({col}, {path}) "
        f"WHEN 'real' THEN json_extract({col}, {path}) "
        f"WHEN 'text' THEN substr(json_extract({col}, {path}), 1, {max_str_expr}) "
        f"END"
    )


def _json_body_slice_expr(col: str, key: str, limit_expr: str) -> str:
    path = f"'$.{key}'"
    if key in ("stdout", "stderr"):
        other = "'$.stderr'" if key == "stdout" else "'$.stdout'"
        cap = f"CASE WHEN json_type({col}, {other}) = 'text' THEN MAX({limit_expr} / 2, 1) ELSE {limit_expr} END"
        return f"CASE WHEN json_type({col}, {path}) = 'text' THEN substr(json_extract({col}, {path}), 1, {cap}) END"
    return f"CASE WHEN json_type({col}, {path}) = 'text' THEN substr(json_extract({col}, {path}), 1, {limit_expr}) END"


def _json_envelope_preview_sql(alias: str, limit_expr: str) -> str:
    """SQL expression that slices known JSON tool envelopes in-place while avoiding
    redundant JSON parses on generic/plain-text tool outputs."""
    col = f"{alias}.content"
    tname = f"COALESCE({alias}.tool_name, '')"

    term_pairs = ", ".join([
        f"'output', {_json_body_slice_expr(col, 'output', limit_expr)}",
        f"'stdout', {_json_body_slice_expr(col, 'stdout', limit_expr)}",
        f"'stderr', {_json_body_slice_expr(col, 'stderr', limit_expr)}",
        f"'error', {_json_scalar_expr(col, 'error', limit_expr)}",
        *(f"'{k}', {_json_scalar_expr(col, k, '256')}" for k in ("exit_code", "success", "ok", "status", "duration_s", "duration_seconds")),
    ])
    term_has_body = (
        f"(json_type({col}, '$.output') = 'text' OR json_type({col}, '$.stdout') = 'text' "
        f"OR json_type({col}, '$.stderr') = 'text')"
    )

    read_pairs = ", ".join([
        f"'content', {_json_body_slice_expr(col, 'content', limit_expr)}",
        f"'error', {_json_scalar_expr(col, 'error', limit_expr)}",
        *(f"'{k}', {_json_scalar_expr(col, k, '256')}" for k in ("total_lines", "file_size", "path", "truncated", "next_offset", "is_binary")),
    ])
    read_has_body = f"json_type({col}, '$.content') = 'text'"

    search_pairs = ", ".join([
        f"'matches_text', {_json_body_slice_expr(col, 'matches_text', limit_expr)}",
        f"'snapshot', {_json_body_slice_expr(col, 'snapshot', limit_expr)}",
        f"'error', {_json_scalar_expr(col, 'error', limit_expr)}",
        *(f"'{k}', {_json_scalar_expr(col, k, '256')}" for k in ("total_count", "count", "truncated", "url", "title")),
    ])
    search_has_body = f"(json_type({col}, '$.matches_text') = 'text' OR json_type({col}, '$.snapshot') = 'text')"

    # SQLite does not guarantee AND short-circuiting, so json_type/json_extract live strictly
    # inside the `CASE WHEN json_valid(...)` branch.
    return (
        f"CASE "
        f"WHEN {tname} IN ('terminal', 'execute_code') AND substr(ltrim({col}), 1, 1) = '{{' AND json_valid({col}) "
        f"THEN CASE WHEN {term_has_body} THEN json_patch('{{}}', json_object({term_pairs})) ELSE substr({col}, 1, {limit_expr}) END "
        f"WHEN {tname} = 'read_file' AND substr(ltrim({col}), 1, 1) = '{{' AND json_valid({col}) "
        f"THEN CASE WHEN {read_has_body} THEN json_patch('{{}}', json_object({read_pairs})) ELSE substr({col}, 1, {limit_expr}) END "
        f"WHEN {tname} IN ('search_files', 'browser_snapshot') AND substr(ltrim({col}), 1, 1) = '{{' AND json_valid({col}) "
        f"THEN CASE WHEN {search_has_body} THEN json_patch('{{}}', json_object({search_pairs})) ELSE substr({col}, 1, {limit_expr}) END "
        f"ELSE substr({col}, 1, {limit_expr}) END"
    )


def _eligibility_sql(alias: str, limit_expr: str, whole_names_sql: str, generic_names_sql: str) -> str:
    # Row ids are global to the store, so other chats' rows interleave with this one: the issuing call
    # is this session's nearest earlier assistant row, and "later in the turn" ends at its next user row.
    col = f"{alias}.content"
    return (
        f"({alias}.role = 'tool' "
        f"AND typeof({col}) = 'text' "
        f"AND length({col}) > {limit_expr} "
        f"AND substr({col}, 1, 6) != (char(0) || 'json:') "
        f"AND COALESCE({alias}.tool_name, '') NOT IN ({whole_names_sql}) "
        f"AND instr({col}, 'MEDIA:') = 0 "
        f"AND NOT ({alias}.tool_name = 'terminal' AND {alias}.tool_call_id IS NOT NULL AND EXISTS ("
        f"SELECT 1 FROM messages AS _ad "
        f"WHERE _ad.id = (SELECT _ap.id FROM messages AS _ap WHERE _ap.session_id = {alias}.session_id "
        f"AND _ap.id < {alias}.id AND _ap.role = 'assistant' ORDER BY _ap.id DESC LIMIT 1) "
        f"AND _ad.tool_calls IS NOT NULL "
        f"AND instr(_ad.tool_calls, {alias}.tool_call_id) > 0 "
        f"AND _ad.tool_calls LIKE '%-p %chat%-q%Message from%')) "
        f"AND NOT (COALESCE({alias}.tool_name, '') NOT IN ({generic_names_sql}) AND EXISTS ("
        f"SELECT 1 FROM messages AS _pm "
        f"WHERE _pm.session_id = {alias}.session_id "
        f"AND _pm.id > {alias}.id AND _pm.id < COALESCE((SELECT _nu.id FROM messages AS _nu "
        f"WHERE _nu.session_id = {alias}.session_id AND _nu.id > {alias}.id AND _nu.role = 'user' "
        f"ORDER BY _nu.id LIMIT 1), 9223372036854775807) "
        f"AND _pm.role = 'assistant' AND _pm.content IS NOT NULL "
        f"AND instr(_pm.content, 'MEDIA:') > 0)))"
    )


def build_tool_preview_select(
    conn,
    alias: str,
    *,
    limit: int,
    extra_whole_tool_names: frozenset[str] = frozenset(),
    named: bool = False,
) -> tuple[str, dict[str, Any] | list[Any]]:
    """Build a ``SELECT`` column list that slices eligible tool outputs inside SQLite.

    Returns ``(columns_sql, params)``. When *named* is True, *params* is a dict of ``:tp_*``
    named parameters; otherwise it is a positional list matching the ``?`` placeholders in
    *columns_sql* (placed in the SELECT list before any WHERE/LIMIT placeholders).
    """
    if type(limit) is not int or limit <= 0:
        raise ValueError("tool_preview_chars must be a positive int")

    whole_names = tuple(sorted(WHOLE_CARD_TOOL_NAMES | frozenset(extra_whole_tool_names)))
    limit_expr = ":tp_limit" if named else str(limit)

    if named:
        whole_sql, whole_params = _sql_in_list(whole_names, named_prefix="tp_whole")
        generic_sql, generic_params = _sql_in_list(_GENERIC_LARGE_TEXT_TOOLS, named_prefix="tp_gen")
        assert isinstance(whole_params, dict) and isinstance(generic_params, dict)
        params_dict: dict[str, Any] = {"tp_limit": limit, **whole_params, **generic_params}
        elig = _eligibility_sql(alias, limit_expr, whole_sql, generic_sql)
        preview_expr = _json_envelope_preview_sql(alias, limit_expr)
        cols: list[str] = []
        for name in _table_columns(conn):
            if name == "content":
                cols.append(f"CASE WHEN {elig} THEN {preview_expr} ELSE {alias}.content END AS content")
            else:
                cols.append(f"{alias}.{name}")
        cols.extend([
            f"CASE WHEN {elig} THEN 1 ELSE 0 END AS _content_truncated",
            f"CASE WHEN {elig} THEN length(CAST({alias}.content AS BLOB)) ELSE NULL END AS _content_bytes",
            f"CASE WHEN {elig} THEN length({alias}.content) ELSE NULL END AS _content_chars",
        ])
        return ", ".join(cols), params_dict

    # Positional mode: elig appears 4 times (content, _content_truncated, _content_bytes, _content_chars),
    # so pass each occurrence's parameter slice in exact SQL evaluation order.
    whole_sql, whole_list = _sql_in_list(whole_names, named_prefix=None)
    generic_sql, generic_list = _sql_in_list(_GENERIC_LARGE_TEXT_TOOLS, named_prefix=None)
    assert isinstance(whole_list, list) and isinstance(generic_list, list)
    elig = _eligibility_sql(alias, limit_expr, whole_sql, generic_sql)
    elig_params = [*whole_list, *generic_list]
    preview_expr = _json_envelope_preview_sql(alias, limit_expr)

    cols = []
    pos_params: list[Any] = []
    for name in _table_columns(conn):
        if name == "content":
            cols.append(f"CASE WHEN {elig} THEN {preview_expr} ELSE {alias}.content END AS content")
            pos_params.extend(elig_params)
        else:
            cols.append(f"{alias}.{name}")
    cols.append(f"CASE WHEN {elig} THEN 1 ELSE 0 END AS _content_truncated")
    pos_params.extend(elig_params)
    cols.append(f"CASE WHEN {elig} THEN length(CAST({alias}.content AS BLOB)) ELSE NULL END AS _content_bytes")
    pos_params.extend(elig_params)
    cols.append(f"CASE WHEN {elig} THEN length({alias}.content) ELSE NULL END AS _content_chars")
    pos_params.extend(elig_params)
    return ", ".join(cols), pos_params


def apply_tool_preview_python(
    rows: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Reference-backend equivalent of :func:`build_tool_preview_select` over decoded row dicts."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("tool_preview_chars must be a positive int")
    whole_names = WHOLE_CARD_TOOL_NAMES | frozenset(extra_whole_tool_names)
    generic_names = frozenset(_GENERIC_LARGE_TEXT_TOOLS)

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        msg = dict(row)
        content = msg.get("content")
        tool_name = msg.get("tool_name") or ""
        if (
            msg.get("role") != "tool"
            or not isinstance(content, str)
            or len(content) <= limit
            or content.startswith(CONTENT_JSON_PREFIX)
            or tool_name in whole_names
            or "MEDIA:" in content
        ):
            out.append(msg)
            continue

        # Agent-delivery terminal call: the issuing call is the nearest earlier assistant row.
        call_id = msg.get("tool_call_id")
        if tool_name == "terminal" and call_id:
            issuer = next((prev for prev in reversed(rows[:idx]) if prev.get("role") == "assistant"), None)
            calls = json.dumps(issuer["tool_calls"]) if issuer and issuer.get("tool_calls") else ""
            if call_id in calls and _DELIVERY_COMMAND_RE.search(calls):
                out.append(msg)
                continue

        # Plugin-media non-generic tool followed later in its turn by an assistant MEDIA: attachment.
        if tool_name not in generic_names:
            turn_rest = itertools.takewhile(lambda nxt: nxt.get("role") != "user", rows[idx + 1:])
            if any(
                nxt.get("role") == "assistant"
                and isinstance(nxt.get("content"), str)
                and "MEDIA:" in nxt["content"]
                for nxt in turn_rest
            ):
                out.append(msg)
                continue

        msg["content"] = _slice_content_python(content, limit)
        msg["content_truncated"] = True
        msg["content_bytes"] = len(content.encode("utf-8"))
        msg["content_chars"] = len(content)
        out.append(msg)
    return out


def _slice_content_python(content: str, limit: int) -> str:
    stripped = content.lstrip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            body_lens = {k: len(parsed[k]) for k in _JSON_BODY_KEYS if isinstance(parsed.get(k), str)}
            body_sum = sum(body_lens.values())
            if body_sum > 0 and (any(n > limit for n in body_lens.values()) or body_sum * 2 >= len(content)):
                rebuilt: dict[str, Any] = {}
                both_std = isinstance(parsed.get("stdout"), str) and isinstance(parsed.get("stderr"), str)
                for k in _JSON_BODY_KEYS:
                    val = parsed.get(k)
                    if isinstance(val, str):
                        cap = max(limit // 2, 1) if (both_std and k in ("stdout", "stderr")) else limit
                        rebuilt[k] = val[:cap]
                err = parsed.get("error")
                if isinstance(err, (bool, int, float)):
                    rebuilt["error"] = err
                elif isinstance(err, str):
                    rebuilt["error"] = err[:limit]
                for k in _JSON_SCALAR_KEYS:
                    val = parsed.get(k)
                    if isinstance(val, (bool, int, float)):
                        rebuilt[k] = val
                    elif isinstance(val, str):
                        rebuilt[k] = val[:256]
                return json.dumps(rebuilt, separators=(",", ":"))
    return content[:limit]


def fetch_rows_by_ids_with_preview(
    conn,
    row_ids: Sequence[int],
    *,
    tool_preview_chars: int,
    extra_whole_tool_names: frozenset[str],
) -> list[Any]:
    """Fetch *row_ids* in order with SQL tool-output preview slicing applied."""
    if not row_ids:
        return []
    cols_sql, preview_params = build_tool_preview_select(
        conn, "messages", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names)
    selected: dict[int, Any] = {}
    for start in range(0, len(row_ids), 900):
        chunk = row_ids[start:start + 900]
        placeholders = ", ".join("?" for _ in chunk)
        selected.update({
            row["id"]: row
            for row in conn.execute(
                f"SELECT {cols_sql} FROM messages WHERE id IN ({placeholders})",
                [*preview_params, *chunk],
            )
        })
    return [selected[row_id] for row_id in row_ids if row_id in selected]


def read_plain_rows_with_preview(
    conn,
    session_id: str,
    *,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    after_id: Optional[int],
    tool_preview_chars: int,
    extra_whole_tool_names: frozenset[str],
) -> list[Any]:
    """Plain single-segment read with SQL tool-output preview slicing."""
    cols_sql, preview_params = build_tool_preview_select(
        conn, "messages", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names)
    sql = (f"SELECT {cols_sql} FROM messages WHERE session_id = ?{active_clause}"
           f"{' AND id > ?' if after_id is not None else ''} ORDER BY id {'DESC' if latest else 'ASC'}")
    params: list[Any] = [*preview_params, session_id] if after_id is None else [*preview_params, session_id, after_id]
    if limit is not None or offset:
        sql += " LIMIT ? OFFSET ?"
        params.extend([-1 if limit is None else limit, offset])
    return conn.execute(sql, params).fetchall()


def get_display_message(
    holder,
    session_id: str,
    message_id: int,
    *,
    include_ancestors: bool = True,
) -> Optional[dict[str, Any]]:
    """Load one display-visible stored row of *session_id* (or its resume lineage) with full content."""
    from persistence.sqlite.conversation._store.messages import _resume_lineage_ids, _row_to_message_dict
    from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE, DISPLAY_VISIBLE_SQL

    if not session_id or type(message_id) is not int or message_id <= 0:
        return None
    session_ids = _resume_lineage_ids(holder, session_id) if include_ancestors else [session_id]
    if not session_ids:
        return None
    placeholders = ", ".join("?" for _ in session_ids)
    row = holder._read_one(
        f"SELECT * FROM messages WHERE id = ? AND session_id IN ({placeholders})"
        f"{_DISPLAY_ACTIVE_CLAUSE}{DISPLAY_VISIBLE_SQL}",
        [message_id, *session_ids],
    )
    if row is None:
        return None
    return _row_to_message_dict(holder, row, warn_context="get_display_message", summary_flag=True)

