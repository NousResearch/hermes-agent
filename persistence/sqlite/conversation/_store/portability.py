"""Rich session rows, cron runs, skill-scaffolded sessions and working directories."""


from typing import Any, Optional
from persistence.sqlite._state.keys import (
    CRON_PRINCIPAL_ID, CRON_REQUEST_PREFIX, cron_request_range, cron_run_from_request, legacy_cron_run_job,
    prefix_range,
)
from persistence.sqlite._state.common import _shape_preview
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import _parse_schema_columns
from persistence.sqlite._schema_ddl import SCHEMA_SQL, _sql_json_extract
from persistence.sqlite.conversation._store.core import _session_row_dict
from persistence.sqlite.conversation._store.sql_common import (
    _PREVIEW_ELIGIBLE_SQL, _PREVIEW_RAW_SELECT, _sql_preview_raw, _sql_session_last_active,
)
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.rules import (
    AUTO_LOAD_SCAFFOLD_SQL_LIKE, SKILL_SCAFFOLD_SQL_LIKE,
)


def _rich_select(
    select_cols: str, where: str, tail: str = "", prompt_select: Optional[str] = "", *,
    include_preview: bool = True,
) -> str:
    """``list_sessions_rich``-shaped SELECT: resolved prompt (``prompt_select`` fragment;
    None omits prompt columns AND the join), preview, last_active. Whitespace matches
    the historical inline queries (SQL text is pinned)."""
    prompt_join = "" if prompt_select is None else "LEFT JOIN system_prompts sp ON sp.hash = s.system_prompt_hash"
    preview_expr = _sql_preview_raw() if include_preview else "NULL AS _preview_raw"
    return f"""
            SELECT {select_cols}{prompt_select or ""},
                {preview_expr},
                {_sql_session_last_active("s")} AS last_active
            FROM sessions s
            {prompt_join}
            WHERE {where}{tail}
        """


_PROMPT_RESOLVED_SQL = "COALESCE(sp.prompt, s.system_prompt) AS _system_prompt_resolved"


_CRON_POLICY_JOB_SQL = (
    "(SELECT CASE WHEN json_valid(r) THEN json_extract(r, '$.cron_job.id') END FROM"
    " (SELECT CASE WHEN json_valid(value) THEN json_extract(value, '$.policy.request_json') END AS r"
    f" FROM state_meta WHERE key = '{POLICY_PREFIX}' || target_session_id))")


_CRON_ADMISSION_SQL = (
    f"principal_id = '{CRON_PRINCIPAL_ID}' AND request_id >= :request_lo AND request_id < :request_hi"
    f" AND ((instr(substr(request_id, {len(CRON_REQUEST_PREFIX) + 1}), ':') = length(:request_lo) - {len(CRON_REQUEST_PREFIX)}"
    " AND instr(substr(request_id, length(:request_lo) + 1), ':') = 0)"
    f" OR {_CRON_POLICY_JOB_SQL} = :job_id)")


_CRON_RUN_IDS_SQL = (
    "SELECT id FROM sessions WHERE source = 'cron' AND id >= :prefix AND id < :prefix_hi"
    " AND substr(id, length(:prefix) + 1) GLOB '[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]'"
    f" UNION ALL SELECT target_session_id FROM session_admissions WHERE {_CRON_ADMISSION_SQL}")


_CRON_EXECUTION_SQL = (
    "(SELECT substr(request_id, length(:request_lo) + 1) FROM session_admissions"
    f" WHERE target_session_id = s.id AND {_CRON_ADMISSION_SQL} LIMIT 1)")


def _compact_session_cols(home) -> str:
    """``s.``-prefixed SELECT list of every SCHEMA_SQL ``sessions`` column except
    prompt storage internals (the compact_rows projection)."""
    from persistence.sqlite.conversation._store.sessions import _SESSION_COMPACT_EXCLUDED
    global _session_compact_cols_sql
    if _session_compact_cols_sql is None:
        declared = _parse_schema_columns(SCHEMA_SQL, home)["sessions"]
        _session_compact_cols_sql = ", ".join(
            f"s.{name}" for name in declared if name not in _SESSION_COMPACT_EXCLUDED
        )
    return _session_compact_cols_sql


def _rich_row(row) -> dict[str, Any]:
    """Session row dict with ``_preview_raw`` shaped into ``preview``."""
    s = _session_row_dict(row)
    s["preview"] = _shape_preview(s.pop("_preview_raw", ""))
    return s


def hydrate_branch_first_messages(holder: StoreHolder, sessions: list[dict[str, Any]]) -> None:
    """Populate ``first_branch_message`` on branched rows (first user prompt after the fork boundary)."""
    targets = [s for s in sessions if s.get("_branched_from")]
    if not targets:
        return
    with holder._read_ctx() as conn:
        for s in targets:
            target_id = s.get("_lineage_root_id") or s["id"]
            fork_id = s.get("fork_after_row_id")
            if isinstance(fork_id, int) and not isinstance(fork_id, bool):
                row = conn.execute(
                    f"SELECT {_PREVIEW_RAW_SELECT} AS _raw FROM messages m "
                    f"WHERE m.session_id = ? AND m.role = 'user' AND m.content IS NOT NULL "
                    f"AND {_PREVIEW_ELIGIBLE_SQL} AND m.id > ? ORDER BY m.id LIMIT 1",
                    (target_id, fork_id),
                ).fetchone()
            else:
                started = float(s.get("started_at") or 0)
                row = conn.execute(
                    f"SELECT {_PREVIEW_RAW_SELECT} AS _raw FROM messages m "
                    f"WHERE m.session_id = ? AND m.role = 'user' AND m.content IS NOT NULL "
                    f"AND {_PREVIEW_ELIGIBLE_SQL} AND m.timestamp >= ? ORDER BY m.timestamp, m.id LIMIT 1",
                    (target_id, started - 0.001),
                ).fetchone()
            if row is not None and (msg := _shape_preview(row["_raw"])):
                s["first_branch_message"] = msg

def _read_rows(holder: StoreHolder, sql: str, params=()) -> list:
    """Pure-read query via ``_read_ctx()`` (never the writer lock: turn persistence must not convoy)."""
    with holder._read_ctx() as conn:
        return conn.execute(sql, params).fetchall()


def distinct_session_cwds(holder: StoreHolder, include_archived: bool = False) -> list[dict[str, Any]]:
    """Distinct non-empty session cwds with usage stats, for repo discovery. Aggregates
    across ALL history; children/branches count (a worktree session is a real
    workspace signal)."""
    where = "cwd IS NOT NULL AND TRIM(cwd) != ''"
    if not include_archived:
        where += " AND archived = 0"
    rows = _read_rows(holder,
        "SELECT cwd AS cwd, COUNT(*) AS sessions, MAX(COALESCE(ended_at, started_at, 0)) AS last_active "
        f"FROM sessions WHERE {where} GROUP BY cwd"
    )
    return [{"cwd": r["cwd"], "sessions": int(r["sessions"] or 0), "last_active": float(r["last_active"] or 0)}
            for r in rows]


def list_cron_job_runs(holder: StoreHolder, job_id: str, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    """Run sessions of one cron job, newest first, in the ``list_sessions_rich`` row shape,
    stamped with ``cron_job_id`` and ``cron_execution_id`` (None for a pre-unified run).

    Pre-unified runs are flat ``cron_{job_id}_{timestamp}`` sessions: a ``[prefix,
    prefix_hi)`` id range. Unified-runtime runs keep their runtime-minted ``local-*`` id, which
    must not change (exact-retry recovery re-derives it), but the scheduler principal admitted
    each under ``cron:<job>:<execution>``: a range of ``idx_session_admissions_cron_request``.
    Both scans scale with this job's runs, never with total cron history or with every local
    session's policy receipt, and skip ``list_sessions_rich``'s compression-chain CTE.

    Limitation (legacy runs had it too): only a run's FIRST session is listed. A run that
    compressed continues in a child session this does not return, and the row's liveness
    (``scheduler_owned``) and detail identity follow that first session, not the tip."""
    prefix, prefix_hi = prefix_range(f"cron_{job_id}_")
    request_lo, request_hi = cron_request_range(job_id)
    query = _rich_select(
        f"s.*, {_CRON_EXECUTION_SQL} AS cron_execution_id", f"s.source = 'cron' AND s.id IN ({_CRON_RUN_IDS_SQL})",
        "\n            ORDER BY s.started_at DESC, s.id DESC\n            LIMIT :limit OFFSET :offset",
        prompt_select=f",\n                {_PROMPT_RESOLVED_SQL}",
    )
    rows = _read_rows(holder, query, {"prefix": prefix, "prefix_hi": prefix_hi, "request_lo": request_lo,
                                   "request_hi": request_hi, "job_id": job_id, "limit": limit, "offset": offset})
    return [{**_rich_row(row), "cron_job_id": job_id} for row in rows]


def _cfg_marker(alias: str, key: str) -> str:
    return _sql_json_extract(f"{alias}.model_config", f"$.{key}")


# A run's work: its root session, the compression continuations of that chain and the delegates any
# of them spawned. Branches and /new resets are the user's own conversations, never the run's.
_CRON_RUN_LINEAGE_SQL = f"""
    WITH RECURSIVE roots(id) AS (
        SELECT id FROM sessions WHERE source = 'cron' AND id IN ({_CRON_RUN_IDS_SQL}) AND started_at > :since
    ), lineage(root_id, id) AS (
        SELECT id, id FROM roots
        UNION
        SELECT l.root_id, c.id FROM lineage l
        JOIN sessions p ON p.id = l.id
        JOIN sessions c ON c.parent_session_id = l.id
        WHERE {_cfg_marker('c', '_branched_from')} IS NULL AND {_cfg_marker('c', '_reset_from')} IS NULL
          AND (c.source = 'subagent' OR {_cfg_marker('c', '_delegate_from')} IS NOT NULL
               OR (p.end_reason = 'compression' AND c.source != 'tool'))
    ), aux AS (
        SELECT session_id,
               SUM(input_tokens + output_tokens + cache_read_tokens + cache_write_tokens) AS tokens,
               SUM(api_call_count) AS calls,
               SUM(CASE WHEN actual_cost_usd > 0 THEN actual_cost_usd ELSE estimated_cost_usd END) AS cost,
               -- unpriced: a stored ``unknown`` (a partial sum included), or a row from before aux
               -- calls stored their status that carries no price at all
               MAX(cost_status = 'unknown' OR (cost_status IS NULL AND actual_cost_usd <= 0
                   AND estimated_cost_usd <= 0)) AS unknown_cost
        FROM session_model_usage
        WHERE task != '' AND session_id IN (SELECT id FROM lineage)
        GROUP BY session_id
    )
    SELECT l.root_id, s.id, s.started_at, s.ended_at, s.end_reason, s.model, s.billing_provider,
           (s.source = 'subagent' OR {_cfg_marker('s', '_delegate_from')} IS NOT NULL) AS is_delegate,
           s.input_tokens, s.output_tokens, s.cache_read_tokens, s.cache_write_tokens, s.api_call_count,
           s.actual_cost_usd, s.estimated_cost_usd, s.cost_status,
           COALESCE(a.tokens, 0) AS aux_tokens, COALESCE(a.calls, 0) AS aux_calls,
           COALESCE(a.cost, 0) AS aux_cost, COALESCE(a.unknown_cost, 0) AS aux_unknown
    FROM lineage l JOIN sessions s ON s.id = l.id LEFT JOIN aux a ON a.session_id = s.id
"""

# Subscription and free routes price nothing per call: their spend is real usage at zero cost.
_INCLUDED_COST_STATUSES = frozenset({"included", "free", "subscription_covered"})


def _session_cost(row) -> tuple[float, str]:
    """``(usd, kind)`` of one session's main-loop spend: ``none`` without a model call."""
    calls = int(row["api_call_count"] or 0)
    tokens = sum(int(row[key] or 0) for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"))
    if not calls and not tokens:
        return 0.0, "none"
    if row["actual_cost_usd"] is not None:
        return float(row["actual_cost_usd"]), "actual"
    status = row["cost_status"] or ""
    if status in _INCLUDED_COST_STATUSES:
        return float(row["estimated_cost_usd"] or 0), "included"
    # A stored ``unknown`` means a call the session summed was unpriced: its positive estimate is a
    # partial sum, never a complete price, so it stays unknown.
    if status == "estimated" or (status != "unknown" and (row["estimated_cost_usd"] or 0) > 0):
        return float(row["estimated_cost_usd"] or 0), "estimated"
    return 0.0, "unknown"


# A run is as certain as its least certain session: one unpriced call makes its total unknown.
_COST_KIND_RANK = {"none": 0, "included": 1, "actual": 2, "estimated": 3, "unknown": 4}


def cron_job_run_usage(holder: StoreHolder, job_id: str, started_after: float) -> list[dict[str, Any]]:
    """One row per agent run of the job started strictly after ``started_after``, oldest first,
    its usage summed over the run's lineage (compression continuations, delegates, auxiliary calls):
    ``session_id``, ``started_at``, ``ended_at``, ``end_reason`` (the chain tip's), ``model``,
    ``billing_provider``, ``tokens``, ``session_tokens`` (input, output and cache reads of the run's own
    sessions: the columns an agent's usage totals sum), ``api_calls``, ``cost_usd`` (None when any part is unpriced)
    and ``cost_kind`` (``none`` | ``included`` | ``actual`` | ``estimated`` | ``unknown``)."""
    holder.flush_token_counts()
    prefix, prefix_hi = prefix_range(f"cron_{job_id}_")
    request_lo, request_hi = cron_request_range(job_id)
    rows = _read_rows(holder, _CRON_RUN_LINEAGE_SQL, {
        "prefix": prefix, "prefix_hi": prefix_hi, "request_lo": request_lo, "request_hi": request_hi,
        "job_id": job_id, "since": float(started_after)})
    runs: dict[str, dict[str, Any]] = {}
    for row in rows:
        run = runs.setdefault(row["root_id"], {"tokens": 0, "session_tokens": 0, "api_calls": 0, "cost_usd": 0.0, "cost_kind": "none",
                                               "ended_at": None, "end_reason": None, "_tip_at": -1.0})
        _fold_run_session(run, row)
    for run in runs.values():
        del run["_tip_at"]
        if run["cost_kind"] == "unknown":
            run["cost_usd"] = None
    return sorted(runs.values(), key=lambda run: (run["started_at"], run["session_id"]))


def _fold_run_session(run: dict[str, Any], row) -> None:
    """Add one lineage session to its run. The outcome is the main chain's newest session's: a
    delegate's lifecycle neither completes nor fails the run that spawned it."""
    if row["id"] == row["root_id"]:
        run.update(session_id=row["id"], started_at=row["started_at"], model=row["model"],
                   billing_provider=row["billing_provider"])
    if not row["is_delegate"] and row["started_at"] >= run["_tip_at"]:
        run.update(_tip_at=row["started_at"], ended_at=row["ended_at"], end_reason=row["end_reason"])
    cost, kind = _session_cost(row)
    if row["aux_calls"] or row["aux_tokens"]:
        cost += float(row["aux_cost"] or 0)
        aux_kind = "unknown" if row["aux_unknown"] else "estimated" if float(row["aux_cost"] or 0) > 0 else "included"
        kind = max(kind, aux_kind, key=_COST_KIND_RANK.__getitem__)
    run["tokens"] += sum(int(row[key] or 0) for key in
                         ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "aux_tokens"))
    run["session_tokens"] += sum(int(row[key] or 0) for key in ("input_tokens", "output_tokens", "cache_read_tokens"))
    run["api_calls"] += int(row["api_call_count"] or 0) + int(row["aux_calls"] or 0)
    run["cost_usd"] += cost
    run["cost_kind"] = max(run["cost_kind"], kind, key=_COST_KIND_RANK.__getitem__)


def cron_run_identity(holder: StoreHolder, session_id: str) -> Optional[dict[str, Any]]:
    """``{"cron_job_id", "cron_execution_id"}`` of a cron run session, else None: a legacy id
    names its job (no execution), a unified-runtime run is one probe of its scheduler admission
    (and, when its request id is ambiguous, of the job its creation receipt's policy names)."""
    legacy_job = legacy_cron_run_job(session_id)
    if legacy_job is not None:
        return {"cron_job_id": legacy_job, "cron_execution_id": None}
    rows = _read_rows(holder,
        "SELECT request_id, " + _CRON_POLICY_JOB_SQL + " AS policy_job FROM session_admissions"
        " WHERE principal_id = ? AND target_session_id = ? ORDER BY seq LIMIT 1", (CRON_PRINCIPAL_ID, session_id))
    run = None
    if rows:
        run = cron_run_from_request(rows[0]["request_id"])
        if run is None and isinstance(rows[0]["policy_job"], str):
            run = cron_run_from_request(rows[0]["request_id"], rows[0]["policy_job"])
    return {"cron_job_id": run[0], "cron_execution_id": run[1]} if run else None


def _get_session_rich_row(holder: StoreHolder, session_id: str, compact_rows: bool = False) -> Optional[dict[str, Any]]:
    """One session with the ``list_sessions_rich`` enriched columns, or None.
    ``compact_rows=True`` omits the ``system_prompt`` blob. Public alias:
    :meth:`get_session_rich_row` (web server hydration)."""
    return _get_session_rich_rows_batch(holder, [session_id], compact_rows=compact_rows).get(session_id)


get_session_rich_row = _get_session_rich_row


def _get_session_rich_rows_batch(
    holder: StoreHolder, session_ids, compact_rows: bool = False, *, include_preview: bool = True,
) -> dict[str, dict[str, Any]]:
    """Enriched rows for many sessions in one query, keyed by id; missing ids are absent
    (a page of compression tips resolves in one round trip)."""
    ids = [sid for sid in session_ids if sid]
    if not ids:
        return {}
    # Old SQLite caps bound variables at 999 (SQLITE_MAX_VARIABLE_NUMBER); limit=10000
    # callers exist. Chunk here — the single choke point.
    _CHUNK = 900
    if len(ids) > _CHUNK:
        result: dict[str, dict[str, Any]] = {}
        for start in range(0, len(ids), _CHUNK):
            result.update(
                _get_session_rich_rows_batch(
                    holder, ids[start:start + _CHUNK], compact_rows=compact_rows, include_preview=include_preview,
                )
            )
        return result
    # Same read-your-writes guarantee as list_sessions_rich.
    holder.flush_token_counts()
    query = _rich_select(
        _compact_session_cols(holder.db_path.parent) if compact_rows else "s.*", f"s.id IN ({','.join('?' for _ in ids)})",
        prompt_select=None if compact_rows else f", {_PROMPT_RESOLVED_SQL}",
        include_preview=include_preview,
    )
    rows = list(map(_rich_row, _read_rows(holder, query, ids)))
    if include_preview:
        hydrate_branch_first_messages(holder, rows)
    return {s["id"]: s for s in rows}


def list_skill_scaffolded_sessions(holder: StoreHolder, limit: int = 200) -> list[dict[str, Any]]:
    """Titled sessions whose first user turn was a ``/skill`` invocation or a gateway
    auto-load scaffold (their titles describe the expanded skill body, not the
    request). Returns ``id``, ``title`` and the first-turn ``content`` so callers can
    re-derive what was typed. Newest first."""
    rows = _read_rows(holder, """
                SELECT s.id, s.title, m.content
                FROM sessions s
                JOIN messages m ON m.id = (
                    SELECT m2.id FROM messages m2
                    WHERE m2.session_id = s.id AND m2.role = 'user'
                      AND m2.content IS NOT NULL
                    ORDER BY m2.timestamp, m2.id LIMIT 1
                )
                WHERE s.title IS NOT NULL AND (m.content LIKE ? OR m.content LIKE ?)
                ORDER BY s.started_at DESC
                LIMIT ?
                """, (SKILL_SCAFFOLD_SQL_LIKE, AUTO_LOAD_SCAFFOLD_SQL_LIKE, int(limit)))
    return [dict(row) for row in rows]


_SQLITE_INT_MIN = -(1 << 63)


_SQLITE_INT_MAX = (1 << 63) - 1


_session_compact_cols_sql: Optional[str] = None
