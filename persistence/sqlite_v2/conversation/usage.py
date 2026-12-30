"""The sqlite-v2 ``usage`` repository: token and cost accounting on the ``usage`` ledger.

``queue_usage`` enqueues a ``call`` row on the holder's usage buffer (``_usage_buffer``): it rides the next state.db
transaction the process makes (a transcript write) or ``flush_usage``'s own. Nothing derived is written: a session's
totals are sums over its ledger (``projections.rollup``), its billing route the newest ``route`` entry or main-loop call
that named one, its attribution rows the ledger grouped by (model, provider, base URL, mode, task). Auxiliary calls are
``aux`` entries, outside the session totals. A prompt-cache clock a delta carries is kept in process and written to
``session_runtime`` by the next flush or clock read.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import weakref
from typing import Any, Iterable, Mapping, Optional

from persistence import SessionId
from persistence.conversation.usage import (
    AuxiliaryTaskUsage, BillingRoute, PromptCacheClockRecord, RouteUsage, TokenCounts, UsageDelta, UsageTotals,
    UsageTotalsQuery,
)
from persistence.core.answering import client_waiting

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ..housekeeping.projections_maint import bump_session_projection_revision
from ..projections import rollup
from ._session_writes import FACETS, LOCAL_PRINCIPAL, append_prefix
from .sessions import own_profile_name

__all__ = ["LATEST", "LEDGER", "LEDGER_COST", "ROUTE_ROW", "SESSION_FACTS", "SQLiteV2UsageRepository"]

logger = logging.getLogger("hermes_state")

_MSG = "('message', 'observation', 'compaction')"

#: The id of the session ``s``'s newest ``route`` entry or main-loop call naming a billing provider: the one row its
#: billing provider and base URL both come from (join it once by rowid; never walk the ledger once per column).
ROUTE_ROW = """(SELECT u.id FROM usage u WHERE u.session_id = s.id
         AND u.entry IN ('route', 'call') AND u.task = '' AND u.billing_provider IS NOT NULL ORDER BY u.id DESC LIMIT 1)"""

#: Per-session facts as correlated expressions over ``s`` (a ``sessions`` row): its model (its newest prefix entry's,
#: else its newest main-loop call's), billing provider (newest ``route`` entry or main-loop call naming one; a reader of
#: the base URL too joins :data:`ROUTE_ROW` instead), billing mode, and its message and tool-call counts (the rollup row
#: when folded, else its entries). The billing mode is the session's own as stored: its newest ``route`` entry carrying
#: one (``''`` included, as set), else its newest main-loop call carrying a non-empty one. A migrated attribution row
#: holds ``''`` for a mode its session never had (legacy's ``session_model_usage`` stores unset as ``''``), and the
#: call path never writes ``''`` itself, so a call's ``''`` is no mode. The write paths resolve a session's current mode
#: by the same rule (``usage.session.billing``, ``usage.route.mode``, ``usage.buffer.flush_inherit``), so a later delta
#: or route change never carries a migrated ``''`` forward as the session's mode.
SESSION_FACTS = {
    "model": """COALESCE(
        (SELECT p.model FROM messages m INDEXED BY messages_edits CROSS JOIN prefixes p ON p.sha256 = m.prefix_sha256
         WHERE m.session_id = s.id AND m.kind != 'message' AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1),
        (SELECT u.model FROM usage u WHERE u.session_id = s.id AND u.entry = 'call' AND u.task = ''
           AND u.model IS NOT NULL ORDER BY u.id DESC LIMIT 1))""",
    "billing_provider": """(SELECT u.billing_provider FROM usage u WHERE u.session_id = s.id
         AND u.entry IN ('route', 'call') AND u.task = '' AND u.billing_provider IS NOT NULL ORDER BY u.id DESC LIMIT 1)""",
    "billing_mode": """(SELECT u.billing_mode FROM usage u WHERE u.session_id = s.id
         AND u.entry IN ('route', 'call') AND u.task = '' AND u.billing_mode IS NOT NULL
         AND (u.entry = 'route' OR u.billing_mode != '') ORDER BY u.id DESC LIMIT 1)""",
    "message_count": f"""COALESCE((SELECT r.live_count FROM pj.session_rollup r WHERE r.session_id = s.id),
        (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG}))""",
    "tool_call_count": f"""COALESCE((SELECT r.tool_call_count FROM pj.session_rollup r WHERE r.session_id = s.id),
        (SELECT COUNT(*) FROM messages m CROSS JOIN parts p ON p.message_id = m.id AND p.kind = 'tool_call'
         WHERE m.session_id = s.id AND m.kind IN {_MSG}))""",
}

#: The session's ledger sum of ``{col}`` since its latest ``absolute`` baseline (``call`` and ``absolute`` entries).
LEDGER = """(SELECT COALESCE(SUM(u.{col}), 0) FROM usage u WHERE u.session_id = s.id AND u.entry IN ('call', 'absolute')
      AND u.id >= COALESCE((SELECT MAX(b.id) FROM usage b WHERE b.session_id = s.id AND b.entry = 'absolute'), 0))"""
#: As ``LEDGER`` with the aggregate ``{agg}`` (``SUM`` keeps an all-unset column NULL, ``TOTAL`` reads it as 0).
LEDGER_COST = """(SELECT {agg}(u.{col}) FROM usage u WHERE u.session_id = s.id AND u.entry IN ('call', 'absolute')
      AND u.id >= COALESCE((SELECT MAX(b.id) FROM usage b WHERE b.session_id = s.id AND b.entry = 'absolute'), 0))"""
#: The newest set ``{col}`` of the session's ``call`` and ``absolute`` entries.
LATEST = """(SELECT u.{col} FROM usage u WHERE u.session_id = s.id AND u.entry IN ('call', 'absolute')
      AND u.{col} IS NOT NULL ORDER BY u.id DESC LIMIT 1)"""

_ROUTE = sql_registry.declare(
    "usage.recent_route", "hot read",
    """WITH last AS (
    SELECT model, billing_provider, COALESCE(billing_base_url, '') AS url, COALESCE(billing_mode, '') AS mode
    FROM usage WHERE session_id = ?1 AND entry = 'call' AND task = '' AND model IS NOT NULL AND model != ''
      AND model != 'unknown' AND COALESCE(billing_provider, '') != '' ORDER BY id DESC LIMIT 1)
SELECT l.model, l.billing_provider, l.url, l.mode,
       (SELECT COALESCE(SUM(x.api_calls), 0) FROM usage x WHERE x.session_id = ?1 AND x.entry = 'call' AND x.task = ''
          AND x.model = l.model AND x.billing_provider = l.billing_provider
          AND COALESCE(x.billing_base_url, '') = l.url AND COALESCE(x.billing_mode, '') = l.mode)
FROM last l""",
    reason="one session's ledger: a backward walk of usage_session to its newest main-loop call, then that route's "
           "calls in the same session range (O(session usage rows))",
    expect="usage_session (session_id=?)",
)
_EXISTS = sql_registry.declare(
    "usage.session_exists", "hot write",
    "SELECT EXISTS (SELECT 1 FROM sessions WHERE id = ?1), "
    "EXISTS (SELECT 1 FROM receipts WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session')",
)
_OWNER = sql_registry.declare(
    "usage.store_owner", "hot write",
    "SELECT owner_principal_id FROM sessions INDEXED BY sessions_created ORDER BY created_at DESC LIMIT 1",
    reason="the newest session only: a backward walk of sessions_created stopped by LIMIT 1",
    expect="sessions_created",
)
_PRINCIPAL = sql_registry.declare(
    "usage.placeholder.principal", "hot write",
    "INSERT INTO principals(id, created_at, kind) VALUES (?1, ?2, 'system') ON CONFLICT(id) DO NOTHING",
)
_PLACEHOLDER = sql_registry.declare(
    "usage.placeholder.session", "hot write",
    "INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?1, ?2, ?3, ?4) "
    "ON CONFLICT(id) DO NOTHING",
)
_PLACEHOLDER_ORIGIN = sql_registry.declare(
    "usage.placeholder.origin", "hot write",
    "INSERT INTO session_origins(session_id, source, created_source, profile_name, updated_at) "
    "VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(session_id) DO NOTHING",
)
_REPLACE_UNKNOWN_SOURCE = sql_registry.declare(
    "usage.placeholder.replace_source", "hot write",
    """UPDATE session_origins
    SET source = ?2,
        created_source = CASE WHEN created_source IS NULL OR created_source IN ('', 'unknown', 'local')
                              THEN ?2 ELSE created_source END,
        updated_at = ?3
    WHERE session_id = ?1 AND source = 'unknown'""",
)
_PREFIX_FACETS = sql_registry.declare(
    "usage.prefix.facets", "hot read",
    f"""SELECT (SELECT pp.system_prompt FROM prefix_prompts pp WHERE pp.sha256 = p.system_prompt_sha256),
           (SELECT pt.tools_json FROM prefix_tools pt WHERE pt.sha256 = p.tools_sha256),
           {', '.join(f'p.{c}' for c in FACETS[2:])}, p.system_prompt_sha256, p.tools_sha256
    FROM messages m INDEXED BY messages_edits
    CROSS JOIN prefixes p ON p.sha256 = m.prefix_sha256
    WHERE m.session_id = ?1 AND m.kind != 'message' AND m.kind = 'prefix'
    ORDER BY m.seq DESC LIMIT 1""",
    reason="one session's newest prefix entry: a backward seek of messages_edits stopped by LIMIT 1",
    expect="messages_edits (session_id=? AND kind=?)",
)
_SESSION_BILLING = sql_registry.declare(
    "usage.session.billing", "hot write",
    """SELECT b.billing_provider, b.billing_base_url,
        (SELECT u.billing_mode FROM usage u INDEXED BY usage_session
         WHERE u.session_id = ?1 AND u.entry IN ('route', 'call') AND u.task = ''
           AND u.billing_mode IS NOT NULL AND (u.entry = 'route' OR u.billing_mode != '')
         ORDER BY u.id DESC LIMIT 1),
        (SELECT COALESCE(SUM(u.api_calls), 0) FROM usage u INDEXED BY usage_session
         WHERE u.session_id = ?1 AND u.entry IN ('call', 'absolute')
           AND u.id >= COALESCE((SELECT MAX(a.id) FROM usage a INDEXED BY usage_session
                                 WHERE a.session_id = ?1 AND a.entry = 'absolute'), 0))
    FROM (SELECT NULL) LEFT JOIN usage b ON b.id = (
        SELECT u.id FROM usage u INDEXED BY usage_session
        WHERE u.session_id = ?1
          AND (u.entry = 'route' OR (u.entry = 'call' AND u.task = '' AND u.billing_provider IS NOT NULL))
        ORDER BY u.id DESC LIMIT 1)""",
    reason="one session's usage rows by usage_session: backward walks stopped by LIMIT 1 (one for the provider and "
           "base URL row, one for the mode) and the session's call sum since its latest absolute baseline",
    expect="usage_session (session_id=?)",
)
_CALL_ROW = sql_registry.declare(
    "usage.call.insert", "hot write",
    """INSERT INTO usage(session_id, turn_id, entry, at, model, billing_provider, billing_base_url,
                  billing_mode, task, api_calls, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                  reasoning_tokens, estimated_cost_usd, actual_cost_usd, cost_status, cost_source, pricing_version)
    VALUES (?1, (SELECT id FROM turns WHERE id = ?2),
            'call', ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)""",
)
_ROW = sql_registry.declare(
    "usage.row", "hot write",
    """INSERT INTO usage(session_id, entry, at, model, billing_provider, billing_base_url, billing_mode, task, api_calls,
                  input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,
                  estimated_cost_usd)
VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)""",
)
_ROUTE_MODE = sql_registry.declare(
    "usage.route.mode", "hot write",
    """SELECT billing_mode FROM usage WHERE session_id = ?1 AND entry IN ('route', 'call') AND task = ''
  AND billing_mode IS NOT NULL AND (entry = 'route' OR billing_mode != '') ORDER BY id DESC LIMIT 1""",
    reason="a backward walk of one session's usage_session range to its newest route-bearing row",
    expect="usage_session (session_id=?)",
)
_CHAIN = sql_registry.declare(
    "usage.aux.chain", "user read",
    """WITH RECURSIVE up(id, kind, depth) AS (
    SELECT ?1, (SELECT kind FROM links WHERE session_id = ?1), 0
    UNION
    SELECT l.from_session_id, (SELECT k.kind FROM links k WHERE k.session_id = l.from_session_id), up.depth + 1
    FROM up CROSS JOIN links l ON l.session_id = up.id
    WHERE up.kind IS NOT 'branch' AND l.from_session_id IS NOT NULL AND up.depth < 100)
SELECT id FROM up""",
    reason="one session's ancestor chain: each hop a links primary-key seek, at most 100 hops (cycle-cut by UNION)",
    expect="SEARCH l USING PRIMARY KEY (session_id=?)",
)
_AUX = sql_registry.declare(
    "usage.aux.by_task", "user read",
    """SELECT u.task, SUM(u.api_calls), SUM(u.input_tokens), SUM(u.output_tokens), SUM(u.cache_read_tokens),
       SUM(u.cache_write_tokens), SUM(u.reasoning_tokens), TOTAL(u.estimated_cost_usd)
FROM json_each(?1) j CROSS JOIN usage u ON u.session_id = j.value
WHERE u.task != '' AND u.entry IN ('call', 'aux') GROUP BY u.task""",
    reason="the chain's sessions only (a short JSON array), each its usage_session range; the GROUP BY sorts the "
           "chain's tasked rows",
    expect="usage_session (session_id=?)",
)
_TOTALS = sql_registry.declare(
    "usage.totals", "analytics",
    f"""SELECT COALESCE(SUM({LEDGER.format(col='input_tokens')} + {LEDGER.format(col='output_tokens')}), 0),
       COALESCE(SUM(COALESCE({LEDGER_COST.format(agg='SUM', col='actual_cost_usd')},
                             {LEDGER_COST.format(agg='TOTAL', col='estimated_cost_usd')})), 0)
FROM sessions s
WHERE NOT EXISTS (SELECT 1 FROM links k WHERE k.session_id = s.id AND k.from_session_id IS NOT NULL)
  AND (:archived OR NOT EXISTS (SELECT 1 FROM session_views v WHERE v.session_id = s.id
                                AND v.principal_id = s.owner_principal_id AND v.archived IS NOT NULL))
  AND (:floor = 0 OR (SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG}
                      LIMIT 1 OFFSET :floor - 1) IS NOT NULL)""",
    reason="totals for a non-default filter, or before the rollup job first folded: every root session (O(sessions), "
           "the analytics class), each its own usage_session and log ranges; the message floor stops at the floor's "
           "entry",
    expect="SCAN s",
)
_FOLDED_TOTALS = sql_registry.declare(
    "usage.totals.folded", "user read",
    "SELECT total_tokens, total_cost_usd FROM pj.rollup_state WHERE singleton = 1 AND folded_at > 0",
)
_CLOCK = sql_registry.declare(
    "usage.clock.read", "hot read",
    """SELECT EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       (SELECT prompt_cache_clock_json FROM session_runtime WHERE session_id = ?1)""",
)
_CLOCK_SET = sql_registry.declare(
    "usage.clock.write", "hot write",
    """INSERT INTO session_runtime(session_id, prompt_cache_clock_json, updated_at)
SELECT ?1, ?2, ?3 WHERE EXISTS (SELECT 1 FROM sessions WHERE id = ?1)
ON CONFLICT(session_id) DO UPDATE SET prompt_cache_clock_json = excluded.prompt_cache_clock_json,
    updated_at = excluded.updated_at""",
)
_LAST_ASSISTANT = sql_registry.declare(
    "usage.clock.last_assistant", "hot read",
    f"""SELECT m.created_at FROM messages m WHERE m.session_id = ?1 AND m.kind IN {_MSG} AND m.role = 'assistant'
  AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq WHERE c.session_id = ?1
                  AND c.kind != 'message' AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq
                  AND (c.kind IN ('compaction', 'prune', 'rewind') OR c.edit_op = 'deactivate'))
ORDER BY m.seq DESC LIMIT 1""",
    reason="a backward walk of one session's (session_id, seq) range to its newest active assistant entry, each "
           "probed against the session's cover entries",
    expect="(session_id=?",
)
# The context generation: the message entries a later compaction or prune covers and no later rewind or deactivate
# covers. An entry counts only under a cover entered after it, so each cover acts on its range up to its own seq - 1;
# the covers' range ends cut the seq line into elementary spans, each wholly inside or outside every clipped cover. One
# sweep over the range ends keeps a running depth of archived (ca) and reverting (cr) covers: a span is kept when at
# least one archived cover and no reverting cover holds it, and the kept spans are counted on the (session_id, seq)
# index: O(covers log covers + archived entries), never per span x cover or per entry x cover.
# A rewind or deactivate outside the archived covers' extent changes no span's count and is left out (none at all
# when nothing is archived).
_GENERATION = sql_registry.declare(
    "usage.cache_generation", "hot read",
    f"""WITH a(lo, hi) AS MATERIALIZED (
    SELECT from_seq, MIN(to_seq, seq - 1) FROM messages INDEXED BY messages_edits_seq
    WHERE session_id = ?1 AND kind != 'message' AND kind IN ('compaction', 'prune')
      AND from_seq IS NOT NULL AND to_seq IS NOT NULL AND MIN(to_seq, seq - 1) >= from_seq),
  r(lo, hi) AS MATERIALIZED (
    SELECT from_seq, MIN(to_seq, seq - 1) FROM messages INDEXED BY messages_edits_seq
    WHERE session_id = ?1 AND kind != 'message' AND (kind = 'rewind' OR edit_op = 'deactivate')
      AND from_seq IS NOT NULL AND to_seq IS NOT NULL AND MIN(to_seq, seq - 1) >= from_seq
      AND from_seq <= (SELECT MAX(hi) FROM a) AND MIN(to_seq, seq - 1) >= (SELECT MIN(lo) FROM a)),
  ev(p, da, dr) AS (SELECT lo, 1, 0 FROM a UNION ALL SELECT hi + 1, -1, 0 FROM a
                    UNION ALL SELECT lo, 0, 1 FROM r UNION ALL SELECT hi + 1, 0, -1 FROM r),
  pt(p, da, dr) AS (SELECT p, SUM(da), SUM(dr) FROM ev GROUP BY p),
  sw(lo, hi, ca, cr) AS (SELECT p, LEAD(p) OVER (ORDER BY p) - 1, SUM(da) OVER (ORDER BY p), SUM(dr) OVER (ORDER BY p)
                         FROM pt),
  kept(lo, hi) AS MATERIALIZED (SELECT lo, hi FROM sw WHERE hi IS NOT NULL AND hi >= lo AND ca > 0 AND cr = 0)
SELECT COUNT(*) FROM kept CROSS JOIN messages m ON m.session_id = ?1 AND m.seq BETWEEN kept.lo AND kept.hi
WHERE m.kind IN {_MSG}""",
    reason="one session's cover entries by messages_edits_seq (its edit overlay, small per session), the elementary "
           "spans between their range ends (the CTE scans, the grouping and the windows' sort run over those few rows), "
           "then the archived spans' entries by (session_id, seq) ranges",
    expect="(session_id=? AND seq>? AND seq<?)",
)

_QUEUE_TARGET = sql_registry.declare(
    "usage.queue.target", "hot read",
    """SELECT EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       (SELECT o.source FROM session_origins o WHERE o.session_id = ?1)""",
)

_clock_lock = threading.Lock()
_pending_clocks: dict[int, dict[str, str]] = {}
# Per holder: the queued session ids known to exist with a non-placeholder source. An id naming no session or still
# carrying the 'unknown' placeholder is read again on its next delta.
_targets_lock = threading.Lock()
_targets: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
_settled_models: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
_settled_routes: weakref.WeakKeyDictionary[Any, dict[str, tuple[str, str, Optional[str], Optional[str]]]] = (
    weakref.WeakKeyDictionary()
)
_TARGETS_MAX = 4096


def _queue_target(holder: Any, session_id: str) -> tuple[bool, Optional[str]]:
    """``(exists, origin_source)`` for ``session_id``; ``(True, None)`` from the cache once it is known."""
    with _targets_lock:
        known = _targets.setdefault(holder, set())
        if session_id in known:
            return True, None
    with holder.read() as conn:
        exists, origin_source = conn.execute(_QUEUE_TARGET, (session_id,)).fetchone()
    if not exists:
        return False, None
    if origin_source != "unknown":
        with _targets_lock:
            if len(known) >= _TARGETS_MAX:
                known.clear()
            known.add(session_id)
    return True, origin_source


def _is_model_settled(holder: Any, sid: str) -> bool:
    with _targets_lock:
        return sid in _settled_models.get(holder, ())


def _mark_model_settled(holder: Any, sid: str) -> None:
    with _targets_lock:
        settled = _settled_models.setdefault(holder, set())
        if len(settled) >= _TARGETS_MAX:
            settled.clear()
        settled.add(sid)


def _settled_route_matches(holder: Any, sid: str, route: BillingRoute) -> bool:
    with _targets_lock:
        hit = _settled_routes.get(holder, {}).get(sid)
    return hit is not None and hit == (route.model, route.billing_provider, route.billing_base_url, route.billing_mode)


def _mark_route_settled(holder: Any, sid: str, model: Optional[str], provider: Optional[str],
                        url: Optional[str], mode: Optional[str]) -> None:
    if not model or not provider:
        return
    with _targets_lock:
        routes = _settled_routes.setdefault(holder, {})
        if len(routes) >= _TARGETS_MAX:
            routes.clear()
        routes[sid] = (model, provider, url, mode)


def _clear_settled_route(holder: Any, sid: str) -> None:
    with _targets_lock:
        routes = _settled_routes.get(holder)
        if routes is not None:
            routes.pop(sid, None)


def invalidate_session_caches(holder: Any, session_ids: Iterable[str]) -> None:
    """Drop per-holder target, model, and billing-route caches for deleted or discarded sessions."""
    if not session_ids:
        return
    with _targets_lock:
        known = _targets.get(holder)
        settled = _settled_models.get(holder)
        routes = _settled_routes.get(holder)
        for sid in session_ids:
            if known is not None:
                known.discard(sid)
            if settled is not None:
                settled.discard(sid)
            if routes is not None:
                routes.pop(sid, None)


def _on_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class SQLiteV2UsageRepository:
    """See ``persistence.conversation.usage.UsageRepository`` for each verb's contract."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    def _drain(self, session_id: Optional[str] = None) -> None:
        """Make queued deltas durable first, unless on a thread running an event loop (which never waits) or answering a
        waiting client (``client_waiting``: the committed totals answer it)."""
        if _on_loop_thread() or client_waiting():
            return
        holder = self._store.holder()
        holder.drain_usage(session_id)
        _write_clocks(holder)

    # ── writes ────────────────────────────────────────────────────────────────

    def record_auxiliary_usage(self, session_id: SessionId, task: str, *, model: Optional[str] = None,
                               billing_provider: Optional[str] = None, billing_base_url: Optional[str] = None,
                               tokens: TokenCounts = TokenCounts(), estimated_cost_usd: Optional[float] = None,
                               api_call_count: int = 1) -> None:
        if not session_id or not task:
            return
        sid = str(session_id)
        now = time.time()
        own_profile = own_profile_name(self._store.store_path)

        def write(conn: Any) -> None:
            exists, retired = conn.execute(_EXISTS, (sid,)).fetchone()
            if not exists:
                if retired:
                    return
                owner = conn.execute(_OWNER).fetchone()
                principal = owner[0] if owner else LOCAL_PRINCIPAL
                conn.execute(_PRINCIPAL, (principal, now))
                conn.execute(_PLACEHOLDER, (sid, principal, "unknown", now))
                conn.execute(_PLACEHOLDER_ORIGIN, (sid, "unknown", "unknown", own_profile, now))
                bump_session_projection_revision(conn)
            conn.execute(_ROW, (sid, "aux", now, model or "unknown", billing_provider or "", billing_base_url or "", "",
                                task, 1 if api_call_count is None else int(api_call_count), tokens.input_tokens,
                                tokens.output_tokens, tokens.cache_read_tokens, tokens.cache_write_tokens,
                                tokens.reasoning_tokens, estimated_cost_usd))
        with translated():
            self._store.holder().write(write)

    def set_billing_route(self, session_id: SessionId, *, provider: str, base_url: str,
                          billing_mode: Optional[str] = None) -> None:
        sid = str(session_id)
        with translated():
            holder = self._store.holder()
            holder.drain_usage(sid)
            _clear_settled_route(holder, sid)

            def write(conn: Any) -> None:
                if not conn.execute(_EXISTS, (sid,)).fetchone()[0]:
                    return
                mode = billing_mode
                if mode is None:
                    row = conn.execute(_ROUTE_MODE, (sid,)).fetchone()
                    mode = row[0] if row else None
                conn.execute(_ROW, (sid, "route", time.time(), None, provider, base_url, mode, "", 0, 0, 0, 0, 0, 0,
                                    None))
            holder.write(write)

    # ── reads ─────────────────────────────────────────────────────────────────

    def recent_route(self, session_id: SessionId) -> Optional[RouteUsage]:
        sid = str(session_id)
        with translated():
            self._drain(sid)
            with self._store.holder().read() as conn:
                row = conn.execute(_ROUTE, (sid,)).fetchone()
        if row is None:
            return None
        model, provider, url, mode, calls = row
        return RouteUsage(route=BillingRoute(model=model, billing_provider=provider or None,
                                             billing_base_url=url or None, billing_mode=mode or None),
                          api_call_count=int(calls or 0))

    def usage_totals(self, query: UsageTotalsQuery = UsageTotalsQuery()) -> UsageTotals:
        # The default filter reads the totals the rollup job folded into rollup_state (minutes stale, one row); a
        # store never folded, or another filter, sums the root sessions' ledgers.
        with translated(), self._store.holder().read() as conn:
            folded = conn.execute(_FOLDED_TOTALS).fetchone() if query == UsageTotalsQuery() else None
            if folded is not None:
                tokens, cost = folded
            else:
                tokens, cost = conn.execute(_TOTALS, {"archived": 1 if query.include_archived else 0,
                                                      "floor": int(query.min_message_count)}).fetchone()
        return UsageTotals(tokens=int(tokens or 0), cost_usd=float(cost or 0.0))

    def auxiliary_usage_by_task(self, session_id: SessionId) -> Mapping[str, AuxiliaryTaskUsage]:
        if not session_id:
            return {}
        with translated(), self._store.holder().read(snapshot=True) as conn:
            chain = [r[0] for r in conn.execute(_CHAIN, (str(session_id),))]
            rows = conn.execute(_AUX, (json.dumps(chain),)).fetchall()
        return {task: AuxiliaryTaskUsage(task=task, api_call_count=int(calls or 0), tokens=TokenCounts(
                    input_tokens=int(i or 0), output_tokens=int(o or 0), cache_read_tokens=int(cr or 0),
                    cache_write_tokens=int(cw or 0), reasoning_tokens=int(rt or 0)),
                    estimated_cost_usd=float(cost or 0.0))
                for task, calls, i, o, cr, cw, rt, cost in rows}

    def prompt_cache_clock(self, session_id: SessionId) -> Optional[PromptCacheClockRecord]:
        sid = str(session_id)
        with translated():
            self._drain(sid)
            with self._store.holder().read(snapshot=True) as conn:
                exists, clock = conn.execute(_CLOCK, (sid,)).fetchone()
                if not exists:
                    return None
                last = None
                if rollup.read_cache_tokens(conn, sid) > 0:
                    row = conn.execute(_LAST_ASSISTANT, (sid,)).fetchone()
                    last = float(row[0]) if row else None
                generation = int(conn.execute(_GENERATION, (sid,)).fetchone()[0])
        return PromptCacheClockRecord(clock=clock, last_assistant_at=last, generation=generation)

    def prompt_cache_generation(self, session_id: SessionId) -> int:
        with translated(), self._store.holder().read() as conn:
            return int(conn.execute(_GENERATION, (str(session_id),)).fetchone()[0])

    # ── queue and barrier ─────────────────────────────────────────────────────

    def queue_usage(self, session_id: SessionId, delta: UsageDelta) -> None:
        route, tokens = delta.route, delta.tokens
        holder = self._store.holder()
        if delta.prompt_cache_clock is not None:
            with _clock_lock:
                _pending_clocks.setdefault(id(holder), {})[str(session_id)] = delta.prompt_cache_clock
        target = str(session_id)
        exists, origin_source = _queue_target(holder, target)
        api_calls = int(delta.api_call_count)
        task = delta.task or ""
        raw_estimated = delta.estimated_cost_usd
        raw_actual = delta.actual_cost_usd
        has_usage = bool(
            tokens.input_tokens or tokens.output_tokens or tokens.cache_read_tokens
            or tokens.cache_write_tokens or tokens.reasoning_tokens or api_calls or raw_estimated
        )
        has_accounted_usage = bool(has_usage or raw_actual)
        row = {
            "session_id": target, "at": time.time(), "entry": "call", "task": task,
            "model": route.model if route is not None else None,
            "billing_provider": route.billing_provider if route is not None else None,
            "billing_base_url": route.billing_base_url if route is not None else None,
            "billing_mode": route.billing_mode if route is not None else None,
            "api_calls": api_calls, "input_tokens": tokens.input_tokens,
            "output_tokens": tokens.output_tokens, "cache_read_tokens": tokens.cache_read_tokens,
            "cache_write_tokens": tokens.cache_write_tokens, "reasoning_tokens": tokens.reasoning_tokens,
            "estimated_cost_usd": float(raw_estimated or 0.0), "actual_cost_usd": raw_actual,
            "cost_status": delta.cost_status, "cost_source": delta.cost_source,
            "pricing_version": delta.pricing_version,
        }
        if exists and origin_source != "unknown" and not task and has_usage and (
            route is None or _settled_route_matches(holder, target, route)
        ):
            holder.usage_buffer.enqueue(row, inherit=True)
            return
        own_profile = own_profile_name(self._store.store_path)
        source = delta.source

        def apply(conn: Any, item: Mapping[str, Any]) -> None:
            _apply_delta(
                conn, holder, item, source=source, own_profile=own_profile,
                has_usage=has_usage, has_accounted_usage=has_accounted_usage,
            )

        holder.usage_buffer.enqueue(row, apply=apply)
        needs_immediate = (
            not exists
            or (origin_source == "unknown" and bool(source))
            or (route is not None and route.model is not None and not _is_model_settled(holder, target))
        )
        if needs_immediate and not _on_loop_thread():
            with translated():
                holder.drain_usage(target)

    def flush_usage(self, timeout: float = 5.0) -> bool:
        try:
            with translated():
                holder = self._store.holder()
                holder.drain_usage(patience_s=max(0.0, float(timeout)))
                _write_clocks(holder)
            return True
        except Exception:
            return False


def _apply_delta(conn: Any, holder: Any, item: Mapping[str, Any], *, source: Optional[str],
                 own_profile: Optional[str], has_usage: bool, has_accounted_usage: bool) -> None:
    """Apply one queued usage delta inside the flush transaction with full placeholder, model, billing-route and
    attribution parity."""
    sid = item["session_id"]
    at = item["at"]
    task = item["task"] or ""
    r_model = item["model"]
    r_provider = item["billing_provider"]
    r_url = item["billing_base_url"]
    r_mode = item["billing_mode"]
    api_calls = int(item["api_calls"])

    exists, retired = conn.execute(_EXISTS, (sid,)).fetchone()
    if not exists:
        if retired:
            logger.warning("dropping queued usage delta for retired session %s", sid)
            return
        src = source or "unknown"
        owner = conn.execute(_OWNER).fetchone()
        principal = owner[0] if owner else LOCAL_PRINCIPAL
        conn.execute(_PRINCIPAL, (principal, at))
        conn.execute(_PLACEHOLDER, (sid, principal, src, at))
        conn.execute(_PLACEHOLDER_ORIGIN, (sid, src, src, own_profile, at))
        bump_session_projection_revision(conn)
    elif source and source != "unknown":
        if conn.execute(_REPLACE_UNKNOWN_SOURCE, (sid, source, at)).rowcount:
            bump_session_projection_revision(conn)

    prefix_row = conn.execute(_PREFIX_FACETS, (sid,)).fetchone()
    facets = dict(zip(FACETS, prefix_row)) if prefix_row is not None else {k: None for k in FACETS}
    known = dict(zip(("system_prompt", "tools_json"), prefix_row[len(FACETS):])) if prefix_row is not None else None
    cur_model = facets["model"]
    cur_provider, cur_url, cur_mode, cur_api_calls = conn.execute(_SESSION_BILLING, (sid,)).fetchone()
    cur_api_calls = int(cur_api_calls or 0)

    new_model = cur_model if cur_model is not None else r_model
    first_accounted_route = (
        not task
        and cur_api_calls == 0
        and has_accounted_usage
        and bool(r_model)
        and bool(r_provider)
        and (new_model != r_model or cur_provider != r_provider)
    )
    if first_accounted_route:
        final_model = r_model
        final_provider = r_provider
        final_url = r_url
        final_mode = r_mode
    elif has_accounted_usage:
        final_model = new_model if new_model is not None else r_model
        final_provider = cur_provider if cur_provider is not None else r_provider
        final_url = cur_url if cur_url is not None else r_url
        final_mode = cur_mode if cur_mode is not None else r_mode
    else:
        final_model = new_model
        final_provider = cur_provider
        final_url = cur_url
        final_mode = cur_mode

    if final_model != cur_model:
        facets["model"] = final_model
        append_prefix(conn, sid, None, facets, "model", at, known=known)

    if has_usage:
        if not task:
            call_model = (r_model or final_model) or None
            call_provider = (r_provider or final_provider) or None
            call_url = (r_url or final_url) or None
            call_mode = (r_mode or final_mode) or None
        else:
            call_model = r_model or None
            call_provider = r_provider or None
            call_url = r_url or None
            call_mode = r_mode or None
    else:
        call_model = call_provider = call_url = call_mode = None

    conn.execute(
        _CALL_ROW,
        (sid, item["turn_id"], at, call_model, call_provider, call_url, call_mode, task, api_calls,
         item["input_tokens"], item["output_tokens"], item["cache_read_tokens"], item["cache_write_tokens"],
         item["reasoning_tokens"], item["estimated_cost_usd"], item["actual_cost_usd"], item["cost_status"],
         item["cost_source"], item["pricing_version"]),
    )

    call_sets_provider = (not task) and (call_provider is not None)
    call_sets_mode = (not task) and (call_mode is not None)
    route_changed = final_provider != cur_provider or final_url != cur_url or final_mode != cur_mode
    need_route = (
        (call_sets_provider and (call_provider != final_provider or call_url != final_url))
        or (call_sets_mode and call_mode != final_mode)
        or (route_changed and (
            (final_provider is not None
             and (not call_sets_provider or call_provider != final_provider or call_url != final_url))
            or (final_mode is not None and (not call_sets_mode or call_mode != final_mode))
        ))
    )
    if need_route:
        conn.execute(_ROW, (sid, "route", at, None, final_provider, final_url, final_mode, "", 0, 0, 0, 0, 0, 0, None))

    if final_model is not None and (cur_api_calls + api_calls) > 0:
        conn.after_commit(
            lambda h=holder, s=sid, m=final_model, p=final_provider, u=final_url, md=final_mode: (
                _mark_model_settled(h, s),
                _mark_route_settled(h, s, m, p, u, md),
            )
        )


def _write_clocks(holder: Any) -> None:
    """Write the clocks queued deltas carried (the newest per session) in one transaction; kept on failure."""
    with _clock_lock:
        pending = _pending_clocks.pop(id(holder), None)
    if not pending:
        return
    now = time.time()
    try:
        holder.write(lambda conn: conn.executemany(_CLOCK_SET, [(sid, clock, now) for sid, clock in pending.items()]))
    except BaseException:
        with _clock_lock:
            _pending_clocks[id(holder)] = {**pending, **_pending_clocks.get(id(holder), {})}
        raise


register_repository("usage", SQLiteV2UsageRepository)
