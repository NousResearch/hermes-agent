"""The sqlite-v2 ``usage_analytics`` repository: the dashboard and insights reads, one statement each.

Every read takes its window's sessions by ``sessions_created`` (dashboard: started strictly after ``started_after``;
insights: at or after ``started_since``, with a source filter matching ``session_origins.source`` or a ``local``
session created from that surface), then reads the facts the statement takes: each session's ``usage.SESSION_FACTS``
and cost sums as correlated index ranges, its token sums (``usage.LEDGER``) in one grouped pass over the window's
ledger ranges. The per-call rows are the ledger grouped as legacy's attribution rows:
(session, model, provider, base URL, mode, task) over ``call`` and ``aux`` entries, unset route fields as ``''``. No
read drains the usage queue.
"""

from __future__ import annotations

from typing import Any, Optional

from persistence.core.identity import JsonValue

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from .usage import LATEST, ROUTE_ROW, SESSION_FACTS

__all__ = ["SQLiteV2UsageAnalytics"]

_MSG = "('message', 'observation', 'compaction')"
_TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens", "api_calls")
_TOKEN_FACT = {col: "api_call_count" if col == "api_calls" else col for col in _TOKENS}
# Every ledger read counts the session's ``call`` and ``absolute`` entries from its latest ``absolute`` baseline on
# (``usage.LEDGER``); the window reads that baseline once per session (``base``).
_SINCE_BASE = "u.session_id = s.id AND u.entry IN ('call', 'absolute') AND u.id >= s.base"
# Legacy initializes estimated_cost_usd to 0.0 on the first counted usage write (even when its estimate is NULL) while
# keeping an unaccounted session NULL and actual_cost_usd NULL until a counted entry carries one. The cost sums run per
# session over usage_session in id order (a float sum's order fixes its last bits); the token sums are integers, so the
# window adds them in one grouped pass over the ledger (``led``).
_FACTS: dict[str, str] = {
    **SESSION_FACTS,
    # Both route columns from one row, joined once by rowid (``rt``, see ``_window``): one backward walk, not two.
    "billing_provider": "rt.billing_provider",
    "billing_base_url": "rt.billing_base_url",
    **{fact: f"COALESCE(l.{col}, 0)" for col, fact in _TOKEN_FACT.items()},
    "estimated_cost_usd": f"(SELECT SUM(COALESCE(u.estimated_cost_usd, 0.0)) FROM usage u WHERE {_SINCE_BASE})",
    "actual_cost_usd": f"(SELECT SUM(u.actual_cost_usd) FROM usage u WHERE {_SINCE_BASE})",
    "cost_status": LATEST.format(col="cost_status"),
    "cost_source": LATEST.format(col="cost_source"),
}
#: The cost facts as aggregates of the window's ledger pass (``led``): the same rows and order as their per-session
#: forms in :data:`_FACTS`, so the same sums to the last bit.
_COST_SUMS = {"estimated_cost_usd": "SUM(COALESCE(u.estimated_cost_usd, 0.0))", "actual_cost_usd": "SUM(u.actual_cost_usd)"}
_REASON = ("the window's sessions only (a sessions_created range), each its own index ranges (usage_session, the "
           "(session_id, seq) log range, its prefix entries); the ledger pass and the groupings sort the window's rows")


def _window(op: str, *, source: bool, order: str = "", facts: tuple[str, ...] = tuple(_FACTS)) -> str:
    """The window CTE ``w``: sessions started ``op`` the cutoff (``:cutoff``), optionally source-filtered, with the
    ``facts`` (names of :data:`_FACTS`) the statement reads, in window order. The ledger sums a statement reads (tokens
    and costs) come from one grouped pass over the window's ledger ranges (``led``), never a correlated read per
    session: the pass walks each session's rows by usage_session in id order, the order the cost sums need."""
    filt = (" AND (o.source = :source OR (o.source = 'local' AND o.created_source = :source))" if source else "")
    summed = [col for col, fact in _TOKEN_FACT.items() if fact in facts]
    costs = [fact for fact in _COST_SUMS if fact in facts]
    sums = [f'SUM(u.{col}) AS {col}' for col in summed] + [f"{_COST_SUMS[fact]} AS {fact}" for fact in costs]
    led = f"""led AS MATERIALIZED (
    SELECT s.id, {', '.join(sums)}
    FROM w0 s CROSS JOIN usage u INDEXED BY usage_session ON {_SINCE_BASE} GROUP BY s.id),
""" if sums else ""
    cols = ",\n       ".join(["s.id", "s.source", "s.started_at", "s.ended_at",
                                *(f"{f'l.{f}' if f in costs else _FACTS[f]} AS {f}" for f in facts)])
    route = (f" LEFT JOIN usage rt ON rt.id = {ROUTE_ROW}"
             if {"billing_provider", "billing_base_url"} & set(facts) else "")
    return f"""w0 AS MATERIALIZED (
    SELECT s.id, o.source AS source, s.created_at AS started_at, s.ended_at AS ended_at,
       COALESCE((SELECT MAX(b.id) FROM usage b WHERE b.session_id = s.id AND b.entry = 'absolute'), 0) AS base
    FROM sessions s INDEXED BY sessions_created LEFT JOIN session_origins o ON o.session_id = s.id
    WHERE s.created_at {op} :cutoff{filt}{order}),
{led}w AS MATERIALIZED (
    SELECT {cols}
    FROM w0 s{' LEFT JOIN led l ON l.id = s.id' if sums else ''}{route})"""


def _attribution(op: str, *, source: bool) -> str:
    filt = (" AND (o.source = :source OR (o.source = 'local' AND o.created_source = :source))" if source else "")
    return f"""a AS MATERIALIZED (
    SELECT u.session_id, COALESCE(u.model, '') AS model, COALESCE(u.billing_provider, '') AS billing_provider,
           COALESCE(u.billing_base_url, '') AS billing_base_url, COALESCE(u.billing_mode, '') AS billing_mode, u.task,
           SUM(u.api_calls) AS api_call_count, SUM(u.input_tokens) AS input_tokens,
           SUM(u.output_tokens) AS output_tokens, SUM(u.cache_read_tokens) AS cache_read_tokens,
           SUM(u.cache_write_tokens) AS cache_write_tokens, SUM(u.reasoning_tokens) AS reasoning_tokens,
           TOTAL(u.estimated_cost_usd) AS estimated_cost_usd, TOTAL(u.actual_cost_usd) AS actual_cost_usd,
           MAX(u.cost_status) AS cost_status, MAX(u.cost_source) AS cost_source, MAX(u.at) AS last_seen
    FROM sessions s INDEXED BY sessions_created LEFT JOIN session_origins o ON o.session_id = s.id
    CROSS JOIN usage u ON u.session_id = s.id
    WHERE s.created_at {op} :cutoff{filt} AND u.entry IN ('call', 'aux')
    GROUP BY u.session_id, COALESCE(u.model, ''), COALESCE(u.billing_provider, ''), COALESCE(u.billing_base_url, ''),
             COALESCE(u.billing_mode, ''), u.task)"""


def _declare(name: str, sql: str) -> str:
    return sql_registry.declare(f"usage_analytics.{name}", "analytics", sql, reason=_REASON, expect="sessions_created")


# The facts each dashboard read takes from the window.
_DAY_FACTS = ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens", "estimated_cost_usd",
              "actual_cost_usd", "api_call_count")
_ROUTE_FACTS = ("model", "billing_provider", *_DAY_FACTS, "tool_call_count")
_TOOL_FACTS = ("model", "billing_provider", "tool_call_count")

_SUMS = """SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
       SUM(cache_read_tokens) AS cache_read_tokens, SUM(reasoning_tokens) AS reasoning_tokens"""

def _session_sums(facts: tuple[str, ...], *, model: bool = False) -> str:
    """The window CTE ``w`` of the dashboard reads that need no session fact but (with ``model``) the model: each
    window session's ``facts`` (token, call and cost sums, names of :data:`_FACTS`) in ONE grouped pass, sessions by
    ``sessions_created`` joined to their ``usage_session`` ranges from their latest ``absolute`` baseline. Grouping by
    ``(created_at, id)``, the index's own order, streams the groups with no sort and no join back to a separate sums
    pass; each session's rows are summed in ledger id order and the sessions come out in the order the window's ``w``
    has, so every sum keeps its last bit. Only the sums the caller reads are taken (an unread one could overflow)."""
    # A session with no counted ledger row (the outer join's one NULL row) reads 0 tokens and calls and NULL costs, as
    # the window's facts do; a counted row adds its estimate (0.0 when unset), as ``_COST_SUMS`` does.
    sums = {fact: f"COALESCE(SUM(u.{col}), 0)" for col, fact in _TOKEN_FACT.items()}
    sums["estimated_cost_usd"] = "SUM(CASE WHEN u.id IS NOT NULL THEN COALESCE(u.estimated_cost_usd, 0.0) END)"
    sums["actual_cost_usd"] = _COST_SUMS["actual_cost_usd"]
    selected = ([f"{SESSION_FACTS['model']} AS model"] if model else []) + [f"{sums[f]} AS {f}" for f in facts]
    cols = ",\n       ".join(selected)
    return f"""w0 AS (
    SELECT s.id, s.created_at AS started_at,
       COALESCE((SELECT MAX(b.id) FROM usage b WHERE b.session_id = s.id AND b.entry = 'absolute'), 0) AS base
    FROM sessions s INDEXED BY sessions_created WHERE s.created_at > :cutoff),
w AS MATERIALIZED (
    SELECT s.id, s.started_at,
       {cols}
    FROM w0 s LEFT JOIN usage u INDEXED BY usage_session ON {_SINCE_BASE}
    GROUP BY s.started_at, s.id)"""


_MODEL_SUMS = ("input_tokens", "output_tokens", "estimated_cost_usd", "api_call_count")

_DAILY = _declare("daily", f"""WITH {_session_sums(_DAY_FACTS)}
SELECT date(started_at, 'unixepoch', 'localtime') AS day, {_SUMS},
       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost, COALESCE(SUM(actual_cost_usd), 0) AS actual_cost,
       COUNT(*) AS sessions, SUM(COALESCE(api_call_count, 0)) AS api_calls
FROM w GROUP BY day ORDER BY day""")

_BY_MODEL = _declare("by_model", f"""WITH {_session_sums(_MODEL_SUMS, model=True)}
SELECT model, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost, COUNT(*) AS sessions,
       SUM(COALESCE(api_call_count, 0)) AS api_calls
FROM w WHERE model IS NOT NULL GROUP BY model ORDER BY SUM(input_tokens) + SUM(output_tokens) DESC""")

_TOTALS_SQL = """SUM(input_tokens) AS total_input, SUM(output_tokens) AS total_output,
       SUM(cache_read_tokens) AS total_cache_read, SUM(reasoning_tokens) AS total_reasoning,
       COALESCE(SUM(estimated_cost_usd), 0) AS total_estimated_cost,
       COALESCE(SUM(actual_cost_usd), 0) AS total_actual_cost, COUNT(*) AS total_sessions,
       SUM(COALESCE(api_call_count, 0)) AS total_api_calls"""
_TOTALS = _declare("totals", f"WITH {_window('>', source=False, facts=_DAY_FACTS)}\nSELECT {_TOTALS_SQL} FROM w")
_TOTALS_MODEL = _declare("totals.model", f"WITH {_window('>', source=False, facts=('model', *_DAY_FACTS))}\n"
                                         f"SELECT {_TOTALS_SQL} FROM w WHERE model IS NOT NULL AND model != ''")

_BY_ROUTE = _declare("by_route", f"""WITH {_window('>', source=False, facts=_ROUTE_FACTS)}
SELECT model, billing_provider, {_SUMS},
       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost, COALESCE(SUM(actual_cost_usd), 0) AS actual_cost,
       COUNT(*) AS sessions, SUM(COALESCE(api_call_count, 0)) AS api_calls, SUM(tool_call_count) AS tool_calls,
       MAX(started_at) AS last_used_at, AVG(input_tokens + output_tokens) AS avg_tokens_per_session
FROM w WHERE model IS NOT NULL AND model != '' GROUP BY model, billing_provider
ORDER BY SUM(input_tokens) + SUM(output_tokens) DESC""")

_TOOL_CALLS_BY_ROUTE = _declare("tool_calls_by_route", f"""WITH {_window('>', source=False, facts=_TOOL_FACTS)}
SELECT model, billing_provider, SUM(COALESCE(tool_call_count, 0)) AS tool_calls
FROM w WHERE model IS NOT NULL AND model != '' GROUP BY model, billing_provider""")

_CALLS_BY_ROUTE = _declare("calls_by_route", f"""WITH {_attribution('>', source=False)}
SELECT model, billing_provider, {_SUMS},
       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost, COALESCE(SUM(actual_cost_usd), 0) AS actual_cost,
       COUNT(DISTINCT session_id) AS sessions, SUM(COALESCE(api_call_count, 0)) AS api_calls,
       MAX(last_seen) AS last_used_at, AVG(input_tokens + output_tokens) AS avg_tokens_per_session
FROM a WHERE model != '' AND task = '' GROUP BY model, billing_provider
ORDER BY SUM(input_tokens) + SUM(output_tokens) DESC""")

_AUX_BY_MODEL_TASK = _declare("aux_by_model_task", f"""WITH {_attribution('>', source=False)}
SELECT model, task, billing_provider, {_SUMS}, COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost,
       COUNT(DISTINCT session_id) AS sessions, SUM(COALESCE(api_call_count, 0)) AS api_calls,
       MAX(last_seen) AS last_used_at
FROM a WHERE task != '' GROUP BY model, task, billing_provider
ORDER BY SUM(input_tokens) + SUM(output_tokens) DESC""")

_SESSION_KEYS = ("id, source, model, started_at, ended_at, message_count, tool_call_count, input_tokens, "
                 "output_tokens, cache_read_tokens, cache_write_tokens, billing_provider, billing_base_url, "
                 "billing_mode, estimated_cost_usd, actual_cost_usd, cost_status, cost_source, api_call_count")


def _insights(source: bool) -> dict[str, str]:
    tag = ".source" if source else ""
    window = _window(">=", source=source, facts=())                # the log reads join the window's ids only
    log = "FROM w CROSS JOIN messages m ON m.session_id = w.id"
    # The pre-prune originals: each prune_rewrite edit keeps its target entry's body before it, which the ALL view
    # serves as an archived twin of the target's role (``_messages_rows``) and the reference stores and counts as a row
    # (rows of every visibility). The edits come from the window sessions' edit-target ranges.
    twins = """FROM w CROSS JOIN messages e INDEXED BY messages_edit_target ON e.session_id = w.id AND e.kind = 'edit'
CROSS JOIN messages t ON t.session_id = e.session_id AND t.seq = e.to_seq"""
    twin = f"e.edit_op = 'prune_rewrite' AND t.kind IN {_MSG}"
    return {
        "sessions": _declare(f"insight.sessions{tag}", f"""WITH {_window('>=', source=source,
                                                                          order=' ORDER BY s.created_at DESC')}
SELECT {_SESSION_KEYS} FROM w"""),
        "tool_results": _declare(f"insight.tool_results{tag}", f"""WITH {window}
SELECT session_id, tool_name, COUNT(*) AS count FROM (
SELECT m.session_id, p.tool_name {log}
CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal = 4
WHERE m.kind IN {_MSG} AND m.role = 'tool' AND p.tool_name IS NOT NULL
UNION ALL
SELECT t.session_id, p.tool_name {twins}
CROSS JOIN parts p ON p.message_id = t.id AND p.ordinal = 4
WHERE {twin} AND t.role = 'tool' AND p.tool_name IS NOT NULL)
GROUP BY session_id, tool_name"""),
        # Each assistant entry's calls as the stored JSON: a call spilled to payloads.db is its body there, never the
        # part's inline preview. The entries holding a call are found by their part keys alone and sorted by id (the
        # order a GROUP BY m.id gave); each one's bodies are concatenated by a lookup of its own parts, so no sorter
        # ever carries a body.
        "tool_calls": _declare(f"insight.tool_calls{tag}", f"""WITH {window},
ids AS MATERIALIZED (
    SELECT m.id {log}
    WHERE m.kind IN {_MSG} AND m.role = 'assistant'
      AND EXISTS (SELECT 1 FROM parts q WHERE q.message_id = m.id AND q.ordinal >= 100) ORDER BY m.id)
SELECT m.session_id,
       (SELECT '[' || group_concat(COALESCE(CAST(pl.data AS TEXT), p.body), ', ') || ']'
        FROM parts p LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
        WHERE p.message_id = m.id AND p.ordinal >= 100) AS tool_calls,
       m.created_at AS timestamp
FROM ids CROSS JOIN messages m ON m.id = ids.id"""),
        # The tool-call payloads that name a skill tool: the substring test the engine applies to each entry's calls.
        "skill_calls": _declare(f"insight.skill_calls{tag}", f"""WITH {window}
SELECT '[' || group_concat(COALESCE(CAST(pl.data AS TEXT), p.body), ', ') || ']' AS tool_calls,
       m.created_at AS timestamp {log}
CROSS JOIN parts p ON p.message_id = m.id AND p.ordinal >= 100
LEFT JOIN pl.payloads pl ON pl.sha256 = p.blob_sha256
WHERE m.kind IN {_MSG} AND m.role = 'assistant' GROUP BY m.id
HAVING instr(tool_calls, 'skill_view') > 0 OR instr(tool_calls, 'skill_manage') > 0"""),
        "message_stats": _declare(f"insight.message_stats{tag}", f"""WITH {window}
SELECT COUNT(*) AS total_messages, SUM(CASE WHEN role = 'user' THEN 1 ELSE 0 END) AS user_messages,
       SUM(CASE WHEN role = 'assistant' THEN 1 ELSE 0 END) AS assistant_messages,
       SUM(CASE WHEN role = 'tool' THEN 1 ELSE 0 END) AS tool_messages
FROM (SELECT m.role {log} WHERE m.kind IN {_MSG}
      UNION ALL
      SELECT t.role {twins} WHERE {twin})"""),
        "model_usage": _declare(f"insight.model_usage{tag}", f"""WITH {_attribution('>=', source=source)}
SELECT session_id, model, billing_provider, billing_base_url, api_call_count, input_tokens, output_tokens,
       cache_read_tokens, cache_write_tokens, reasoning_tokens, estimated_cost_usd, actual_cost_usd, cost_status,
       cost_source, billing_mode
FROM a"""),
    }


_INSIGHTS = {False: _insights(False), True: _insights(True)}


class SQLiteV2UsageAnalytics:
    """See ``persistence.conversation.usage.UsageAnalytics`` for each read's contract."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    def _rows(self, sql: str, params: dict[str, Any]) -> list[dict[str, JsonValue]]:
        with translated(), self._store.holder().read() as conn:
            cursor = conn.execute(sql, params)
            names = [d[0] for d in cursor.description]
            rows = [dict(zip(names, row)) for row in cursor.fetchall()]
        return rows

    def _insight(self, key: str, started_since: float, source: Optional[str]) -> list[dict[str, JsonValue]]:
        params: dict[str, Any] = {"cutoff": float(started_since)}
        if source:
            params["source"] = source
        return self._rows(_INSIGHTS[bool(source)][key], params)

    def daily_usage(self, *, started_after: float) -> list[dict[str, JsonValue]]:
        return self._rows(_DAILY, {"cutoff": float(started_after)})

    def session_usage_by_model(self, *, started_after: float) -> list[dict[str, JsonValue]]:
        return self._rows(_BY_MODEL, {"cutoff": float(started_after)})

    def session_usage_totals(self, *, started_after: float, model_rows_only: bool = False) -> dict[str, JsonValue]:
        return self._rows(_TOTALS_MODEL if model_rows_only else _TOTALS, {"cutoff": float(started_after)})[0]

    def session_usage_by_route(self, *, started_after: float) -> list[dict[str, JsonValue]]:
        return self._rows(_BY_ROUTE, {"cutoff": float(started_after)})

    def session_tool_calls_by_route(self, *, started_after: float) -> list[dict[str, JsonValue]]:
        return self._rows(_TOOL_CALLS_BY_ROUTE, {"cutoff": float(started_after)})

    def call_usage_by_route(self, *, started_after: float) -> list[dict[str, JsonValue]]:
        return self._rows(_CALLS_BY_ROUTE, {"cutoff": float(started_after)})

    def auxiliary_usage_by_model_task(self, *, started_after: float) -> list[dict[str, JsonValue]]:
        return self._rows(_AUX_BY_MODEL_TASK, {"cutoff": float(started_after)})

    def insight_sessions(self, *, started_since: float, source: Optional[str] = None) -> list[dict[str, JsonValue]]:
        return self._insight("sessions", started_since, source)

    def insight_tool_result_counts(self, *, started_since: float,
                                   source: Optional[str] = None) -> list[dict[str, JsonValue]]:
        return self._insight("tool_results", started_since, source)

    def insight_tool_call_payloads(self, *, started_since: float,
                                   source: Optional[str] = None) -> list[dict[str, JsonValue]]:
        return [{"session_id": r["session_id"], "tool_calls": r["tool_calls"]}
                for r in self._insight("tool_calls", started_since, source)]

    def insight_skill_call_payloads(self, *, started_since: float,
                                    source: Optional[str] = None) -> list[dict[str, JsonValue]]:
        return self._insight("skill_calls", started_since, source)

    def insight_message_stats(self, *, started_since: float, source: Optional[str] = None) -> dict[str, JsonValue]:
        return self._insight("message_stats", started_since, source)[0]

    def insight_model_usage(self, *, started_since: float, source: Optional[str] = None) -> list[dict[str, JsonValue]]:
        return self._insight("model_usage", started_since, source)


register_repository("usage_analytics", SQLiteV2UsageAnalytics)
