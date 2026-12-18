"""Opt-in SQL preview projection for long generic tool outputs (HADESK-352).

Initial transcript page loads (Desktop/Webapp) opt into ``tool_preview_chars``
so multi-megabyte ``terminal``/``read_file``/generic tool payloads are sliced
inside SQLite before crossing the C/Python boundary. Structured card tool
results (diffs, clarify, todos, generated images, delegate, connectors, MCP
setup, theme picker, setup steps, agent delivery, and plugin media) always stay
whole.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from persistence.conversation.messages import (
    GENERIC_LARGE_TEXT_TOOL_NAMES,
    TOOL_PREVIEW_ENVELOPE_FAMILIES,
    WHOLE_CARD_TOOL_NAMES,
)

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
    branches = []
    for names, body_keys, scalar_keys in TOOL_PREVIEW_ENVELOPE_FAMILIES:
        pairs = ", ".join([
            *(f"'{k}', {_json_body_slice_expr(col, k, limit_expr)}" for k in body_keys),
            f"'error', {_json_scalar_expr(col, 'error', limit_expr)}",
            *(f"'{k}', {_json_scalar_expr(col, k, '256')}" for k in scalar_keys),
        ])
        has_body = " OR ".join(f"json_type({col}, '$.{k}') = 'text'" for k in body_keys)
        # SQLite does not guarantee AND short-circuiting, so json_type/json_extract live strictly
        # inside the `CASE WHEN json_valid(...)` branch.
        branches.append(
            f"WHEN {tname} IN ({', '.join(repr(n) for n in names)}) "
            f"AND substr(ltrim({col}), 1, 1) = '{{' AND json_valid({col}) "
            f"THEN CASE WHEN ({has_body}) THEN json_patch('{{}}', json_object({pairs})) "
            f"ELSE substr({col}, 1, {limit_expr}) END "
        )
    return f"CASE {''.join(branches)}ELSE substr({col}, 1, {limit_expr}) END"


def _id_variants_sql(expr: str) -> list[str]:
    """SQL for one id and, when it is a bridged ``a|b`` id, each half (NULL otherwise)."""
    bar = f"instr({expr}, '|')"
    return [
        expr,
        f"CASE WHEN {bar} > 0 THEN substr({expr}, 1, {bar} - 1) END",
        f"CASE WHEN {bar} > 0 THEN substr({expr}, {bar} + 1) END",
    ]


def _eligibility_sql(alias: str, limit_expr: str, whole_names_sql: str, generic_names_sql: str) -> str:
    # Row ids are global to the store, so other chats' rows interleave with this one: the issuing call
    # is this session's nearest earlier assistant row, and "later in the turn" ends at its next user row.
    col = f"{alias}.content"
    # A call issued this result when their pairing ids meet, as in session_rules.turns.tool_call_id_variants
    # and tool_result_id_variants: a call's call_id, id and response_item_id, the result's tool_call_id, and
    # both halves of a bridged ``call_id|response_item_id`` on either side.
    call_ids = [v for key in ("call_id", "id", "response_item_id")
                for v in _id_variants_sql(f"json_extract(_ad.tool_calls, _tc.fullkey || '.{key}')")]
    issued_by_call = (
        f"EXISTS (SELECT 1 FROM json_each(json_array({', '.join(call_ids)})) AS _cv "
        f"JOIN json_each(json_array({', '.join(_id_variants_sql(f'{alias}.tool_call_id'))})) AS _rv "
        f"ON _cv.value = _rv.value WHERE _cv.value <> '')"
    )
    return (
        f"({alias}.role = 'tool' "
        f"AND typeof({col}) = 'text' "
        f"AND length({col}) > {limit_expr} "
        f"AND substr({col}, 1, 6) != (char(0) || 'json:') "
        # A row with no tool_name may be a card (a legacy patch diff), so it stays whole.
        f"AND COALESCE({alias}.tool_name, '') NOT IN ('', {whole_names_sql}) "
        f"AND instr({col}, 'MEDIA:') = 0 "
        f"AND NOT ({alias}.tool_name = 'terminal' AND {alias}.tool_call_id IS NOT NULL AND EXISTS ("
        f"SELECT 1 FROM messages AS _ad "
        f"WHERE _ad.id = (SELECT _ap.id FROM messages AS _ap WHERE _ap.session_id = {alias}.session_id "
        f"AND _ap.id < {alias}.id AND _ap.role = 'assistant' ORDER BY _ap.id DESC LIMIT 1) "
        f"AND _ad.tool_calls IS NOT NULL "
        # The delivery command must be on the call that issued this result, not a parallel one;
        # the whole-array LIKE keeps json_each off every other assistant row.
        f"AND CASE WHEN _ad.tool_calls LIKE '%-p %chat%-q%Message from%' AND json_valid(_ad.tool_calls) "
        f"THEN EXISTS (SELECT 1 FROM json_each(_ad.tool_calls) AS _tc "
        f"WHERE {issued_by_call} "
        f"AND _tc.value LIKE '%-p %chat%-q%Message from%') ELSE 0 END)) "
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
        generic_sql, generic_params = _sql_in_list(GENERIC_LARGE_TEXT_TOOL_NAMES, named_prefix="tp_gen")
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
    generic_sql, generic_list = _sql_in_list(GENERIC_LARGE_TEXT_TOOL_NAMES, named_prefix=None)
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
    before_id: Optional[int] = None,
) -> list[Any]:
    """Plain single-segment read with SQL tool-output preview slicing."""
    cols_sql, preview_params = build_tool_preview_select(
        conn, "messages", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names)
    bound_clause = ""
    bound_params: list[Any] = []
    if after_id is not None:
        bound_clause = " AND id > ?"
        bound_params.append(after_id)
    elif before_id is not None:
        bound_clause = " AND id < ?"
        bound_params.append(before_id)
    sql = f"SELECT {cols_sql} FROM messages WHERE session_id = ?{active_clause}{bound_clause} ORDER BY id {'DESC' if latest else 'ASC'}"
    params: list[Any] = [*preview_params, session_id, *bound_params]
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
    """Load one display-visible stored row of *session_id* (or its resume lineage) with full content; ``None``
    when the display read hides its message, e.g. a rewind in a compression child removed the child's copy."""
    from persistence.sqlite.conversation._store.messages import _resume_lineage_ids, _row_to_message_dict
    from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE, DISPLAY_VISIBLE_SQL
    from persistence.sqlite.conversation._store.sql_common import _in_one_read

    if not session_id or type(message_id) is not int or message_id <= 0:
        return None
    session_ids = _resume_lineage_ids(holder, session_id) if include_ancestors else [session_id]
    if not session_ids:
        return None
    placeholders = ", ".join("?" for _ in session_ids)

    def read(conn):
        row = conn.execute(
            f"SELECT * FROM messages WHERE id = ? AND session_id IN ({placeholders})"
            f"{_DISPLAY_ACTIVE_CLAUSE}{DISPLAY_VISIBLE_SQL}",
            [message_id, *session_ids],
        ).fetchone()
        return None if row is None or _display_hides(holder, conn, row, session_ids) else row

    row = _in_one_read(holder, read)
    if row is None:
        return None
    return _row_to_message_dict(holder, row, warn_context="get_display_message", summary_flag=True)


def _display_hides(holder, conn, row, session_ids: list[str]) -> bool:
    """Whether the lineage display read hides *row*'s message because its newest copy was removed.

    The cheap read is of the removed rows newer than *row* (identities only, no bodies). Only when one shares a
    copy identity with *row* does the display projection itself (``_dedupe_display_generations``) decide, since
    a still newer live copy (a compaction replacing the removed one) keeps the message shown."""
    from persistence.sqlite.conversation._store.identity import _uid_list
    from persistence.sqlite.conversation._store.messages import (
        _REMOVED_IDENTITY_COLUMNS, STEER_DISPLAY_KIND, _dedupe_display_generations, _display_dedupe_key,
        _display_identity, _with_removed_identities,
    )
    from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE, _lineage_rows_sql

    def copies(r, stored=None) -> set[Any]:
        uids = (r["message_uid"], *_uid_list(r["absorbed_message_uids"]))
        return {stored or _display_identity(_display_dedupe_key(holder, r)), *(("uid", uid) for uid in uids if uid)}

    removed = conn.execute(_lineage_rows_sql(_REMOVED_IDENTITY_COLUMNS, session_ids,
                                             " AND active = 0 AND compacted = 0 AND id > ?"),
                           (*session_ids, row["id"])).fetchall()
    if not removed:
        return False
    mine = copies(row)
    if not any(mine & copies(r, r["display_identity"] if r["display_kind"] != STEER_DISPLAY_KIND else None)
               for r in removed):
        return False
    shown_rows = conn.execute(_lineage_rows_sql("*", session_ids, _DISPLAY_ACTIVE_CLAUSE), tuple(session_ids)).fetchall()
    members: dict[Any, list[int]] = {}
    shown = {r["id"] for r in _dedupe_display_generations(
        holder, _with_removed_identities(holder, shown_rows, session_ids, conn), drop_removed=True, members=members)}
    return not any(row["id"] in ids and shown.intersection(ids) for ids in members.values())

