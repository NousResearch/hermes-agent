"""Forward steps for the per-segment usage ledger and the store-wide families.

- ``usage``: per segment in chain order, one entry per ``session_model_usage`` row (``call`` for the main loop, task
  ``''``, else ``aux``; by ``last_seen`` then rowid, so the newest is the highest id as legacy's recent route reads
  it), one ``route`` entry with the session's billing route, one ``absolute`` entry with its counters last, so the
  provider's fold reads the legacy totals (the calls before the baseline are not summed), route and attribution
  back.
- ``state_meta``: every legacy key in rowid order: the ledger families to their typed homes (``_fwd_ledgers``), the
  store keys to the ``store`` row, the per-segment runtime keys to ``session_runtime``, the legacy FTS bookkeeping and
  finished cursors dropped (counted by name), and every other key verbatim (sqlite-v2's ``state_meta`` is a plain
  door; ``gateway.local_legacy.v1:``, ``gateway.history_control.v1.`` and ``gateway.retired_route.v1.`` among them).
  A verbatim key is stamped ``now + rowid`` microseconds, so first-stored order stays the legacy rowid order.
- ``routes``: routing entries verbatim, peer generations, hygiene, heartbeats, the runtime epoch, one free turn lease
  per session, and the hosted-room rows into the provider's own hosted tables.
"""

from __future__ import annotations

from typing import Any, Optional

from ._fwd_ledgers import meta_key, residual
from ._ledgers import RESULT_PREFIX
from ._runner import Ctx

__all__ = ["UNSUPPORTED_KEY_FAMILIES", "step_routes", "step_state_meta", "step_usage"]

_COUNTERS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
_USAGE_COLUMNS = ("session_id", "entry", "at", "model", "billing_provider", "billing_base_url",
                  "billing_mode", "task", "api_calls", *_COUNTERS, "estimated_cost_usd", "actual_cost_usd",
                  "cost_status", "cost_source", "pricing_version")

# Key families whose typed home this migrator does not build: a store holding any is refused.
UNSUPPORTED_KEY_FAMILIES = {
    "gateway.terminal_worker.v1.": "terminal_receipts",
    "gateway.api.binding.v1.": "api_binding",
    "gateway.api.conversation.v1.": "api_conversation",
    "gateway.deferred_pick.v1.": "deferred_pick",
    "gateway.queued_replacement.v1.": "queued_replacement",
    "gateway.media.retired.v1.": "media_retired",
    "gateway.spillover.retired.v1.": "spillover_retired",
}
# Legacy index bookkeeping and finished cursors sqlite-v2 derives or no longer needs.
_DROPPED = frozenset({"message_uid_backfill_id", "legacy_refusal_repair_session_cursor",
                      "legacy_refusal_repair_scanned", "legacy_refusal_repair_pending"})
_STORE_KEYS = frozenset({"store_instance_id", "store_created_at_utc", "db_file_generation"})
_PROFILE_EPOCH = "prompt_refresh.epoch"
_PROMPT_EPOCH = "prompt_refresh.epoch:"
_VIEWER_CLOSE = "gateway.viewer_close.v1:"


def step_usage(ctx: Ctx) -> dict[str, int]:
    """The usage ledger per session (one legacy session each), in chain order."""
    zero = " AND ".join(f"COALESCE(s.{key}, 0) = 0" for key in (*_COUNTERS, "api_call_count"))
    tokens = ", ".join(f"COALESCE(s.{key}, 0)" for key in _COUNTERS)
    ctx.conn.execute(f"""
        INSERT INTO main.usage ({', '.join(_USAGE_COLUMNS)})
        SELECT {', '.join(_USAGE_COLUMNS)} FROM (
          SELECT g.sess AS session_id, g.ord, 0 AS phase,
                 u.last_seen AS k, u.rowid AS r, CASE WHEN u.task = '' THEN 'call' ELSE 'aux' END AS entry,
                 COALESCE(u.last_seen, u.first_seen, s.started_at) AS at, u.model,
                 u.billing_provider, u.billing_base_url, u.billing_mode, u.task, u.api_call_count AS api_calls,
                 u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens, u.reasoning_tokens,
                 u.estimated_cost_usd, u.actual_cost_usd, u.cost_status, u.cost_source, NULL AS pricing_version
          FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id JOIN old.session_model_usage u ON u.session_id = g.seg_id
          UNION ALL
          SELECT g.sess, g.ord, 1, NULL, 0, 'route', s.started_at, NULL,
                 s.billing_provider, s.billing_base_url, s.billing_mode, '', 0, 0, 0, 0, 0, 0, NULL, NULL, NULL, NULL,
                 NULL
          FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id
          WHERE s.billing_provider IS NOT NULL OR s.billing_base_url IS NOT NULL OR s.billing_mode IS NOT NULL
          UNION ALL
          SELECT g.sess, g.ord, 2, NULL, 0, 'absolute',
                 COALESCE(s.last_activity_at, s.started_at), NULL, NULL, NULL, NULL, '', COALESCE(s.api_call_count, 0),
                 {tokens}, s.estimated_cost_usd, s.actual_cost_usd, s.cost_status, s.cost_source, s.pricing_version
          FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id
          WHERE NOT ({zero} AND s.estimated_cost_usd IS NULL AND s.actual_cost_usd IS NULL))
        ORDER BY session_id, ord, phase, k, r""")
    counts = {
        "usage_entries": ctx.one("SELECT COUNT(*) FROM main.usage"),
        "usage_orphan_rows": ctx.one("SELECT COUNT(*) FROM old.session_model_usage"
                                     " WHERE session_id NOT IN (SELECT seg_id FROM w.seg)"),
        "usage_estimate_null_read_as_zero": ctx.one(
            f"SELECT COUNT(*) FROM old.sessions s WHERE s.estimated_cost_usd IS NULL AND NOT ({zero})"),
    }
    for name, n in counts.items():
        ctx.count(name, n)
    return counts


def _int(value: Optional[str]) -> int:
    try:
        return int(value) if value is not None else 0
    except ValueError:
        return 0


def _runtime(ctx: Ctx, session_id: str, at: float, **fields: Any) -> None:
    names = ", ".join(fields)
    sets = ", ".join(f"{key} = excluded.{key}" for key in fields)
    ctx.conn.execute(f"INSERT INTO main.session_runtime (session_id, {names}, updated_at)"
                     f" VALUES (?, {', '.join('?' * len(fields))}, ?) ON CONFLICT (session_id) DO UPDATE SET {sets}",
                     (session_id, *fields.values(), at))


def _family(key: str) -> Optional[str]:
    return next((family for prefix, family in UNSUPPORTED_KEY_FAMILIES.items() if key.startswith(prefix)), None)


def step_state_meta(ctx: Ctx) -> dict[str, int]:
    """Every legacy ``state_meta`` key accounted, in legacy rowid order."""
    # Admission result values (hundreds of MB on a real store) stay unread here: ``admission_results`` moved them.
    rows = [tuple(r) for r in ctx.conn.execute(
        "SELECT rowid, key, CASE WHEN substr(key, 1, ?) = ? THEN NULL ELSE value END FROM old.state_meta ORDER BY rowid",
        (len(RESULT_PREFIX), RESULT_PREFIX))]
    ctx.conn.execute("INSERT INTO main.migrations (name, applied_at) VALUES ('import:legacy', ?)", (ctx.now,))
    counts: dict[str, int] = {}

    def bump(name: str) -> None:
        counts[name] = counts.get(name, 0) + 1

    for rowid, key, value in rows:
        at = ctx.now + rowid * 1e-6
        if (ledger := meta_key(ctx, rows, rowid, key, value, at)) is not None:
            bump(ledger)
        elif key in _STORE_KEYS:
            bump("state_meta_store")                        # P2 stamped the staged files with them
        elif key == _PROFILE_EPOCH:
            ctx.conn.execute("UPDATE main.store SET prompt_refresh_epoch = ? WHERE singleton = 1", (_int(value),))
            bump("state_meta_store")
        elif key.startswith("fts_") or key in _DROPPED:
            bump(f"state_meta_dropped:{key}")
        elif value is None:
            bump("state_meta_null_value_dropped")
        elif key.startswith(_PROMPT_EPOCH):
            _runtime(ctx, key[len(_PROMPT_EPOCH):], at, prompt_refresh_epoch=_int(value))
            bump("state_meta_session_runtime")
        elif key.startswith(_VIEWER_CLOSE):
            _runtime(ctx, key[len(_VIEWER_CLOSE):], at, viewer_closed_at=at, viewer_close_record=value)
            bump("state_meta_session_runtime")
        elif (family := _family(key)) is not None:
            bump(f"state_meta_unsupported:{family}")
        else:
            bump(residual(ctx, key, value, at))
    counts["state_meta_keys"] = len(rows)
    counts["state_meta_residual"] = ctx.one("SELECT COUNT(*) FROM main.state_meta")
    for name, n in counts.items():
        ctx.count(name, n)
    return counts


def _hosted(ctx: Ctx) -> int:
    """The legacy hosted-room rows into the provider's hosted tables (created in P2), by the columns both share."""
    c, rows = ctx.conn, 0
    for (name,) in c.execute("SELECT name FROM old.sqlite_master WHERE type = 'table' AND name LIKE 'hosted_room%'"
                             " ORDER BY name").fetchall():
        target = {r[1] for r in c.execute(f'PRAGMA main.table_info("{name}")')}
        if not target:
            raise RuntimeError(f"the legacy hosted-room table {name} has no sqlite-v2 home")
        columns = [r[1] for r in c.execute(f'PRAGMA old.table_info("{name}")') if r[1] in target]
        names = ", ".join(f'"{col}"' for col in columns)
        c.execute(f'INSERT INTO main."{name}" ({names}) SELECT {names} FROM old."{name}" ORDER BY rowid')
        rows += ctx.one(f'SELECT COUNT(*) FROM old."{name}"')
    return rows


def step_routes(ctx: Ctx) -> dict[str, int]:
    """Routes, peer generations, hygiene, backends, epochs, turn leases and the hosted-room tables."""
    c = ctx.conn
    c.execute("""INSERT INTO main.routes (route_scope, session_key, entry_text, session_ref, updated_at)
                 SELECT scope, session_key, entry_json, CASE WHEN json_type(entry_json, '$.session_id') = 'text'
                        THEN json_extract(entry_json, '$.session_id') END, updated_at
                 FROM old.gateway_routing WHERE json_valid(entry_json) ORDER BY rowid""")
    c.execute("""INSERT INTO main.peer_boundaries (source, session_key, generation, session_id, end_reason, at)
                 SELECT source, session_key, generation, NULL, 'import', ? FROM old.conversation_generations
                 WHERE generation >= 1 ORDER BY source, session_key""", (ctx.now,))
    c.execute("""INSERT INTO main.hygiene_runtime (session_key, failure_streak, updated_at)
                 SELECT session_key, MAX(failure_streak, 0), ? FROM old.gateway_hygiene_state ORDER BY session_key""",
              (ctx.now,))
    c.execute("""INSERT INTO main.backends (id, profile, pid, host, started_at, last_heartbeat)
                 SELECT backend_id, profile, pid, host, started_at, last_heartbeat FROM old.gateway_heartbeats
                 ORDER BY backend_id""")
    c.execute("INSERT INTO main.epochs (epoch, instance_id, started_at) SELECT epoch, instance_id, ?"
              " FROM old.runtime_epoch WHERE true ON CONFLICT (epoch) DO UPDATE SET instance_id = excluded.instance_id",
              (ctx.now,))
    c.execute("""INSERT INTO main.leases (session_id, resource, generation, revision)
                 SELECT g.sess, 'turn', MAX(COALESCE(s.runtime_generation, 0)), MAX(COALESCE(s.runtime_revision, 0))
                 FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id GROUP BY g.sess ORDER BY g.sess""")
    counts = {
        "routes": ctx.one("SELECT COUNT(*) FROM main.routes"),
        "routes_invalid_json": ctx.one("SELECT COUNT(*) FROM old.gateway_routing WHERE NOT json_valid(entry_json)"),
        "routes_without_session": ctx.one("SELECT COUNT(*) FROM main.routes WHERE session_ref IS NOT NULL AND"
                                          " session_ref NOT IN (SELECT seg_id FROM w.seg)"),
        "peer_boundaries": ctx.one("SELECT COUNT(*) FROM main.peer_boundaries"),
        "peer_generation_zero": ctx.one("SELECT COUNT(*) FROM old.conversation_generations WHERE generation < 1"),
        "hygiene_runtime": ctx.one("SELECT COUNT(*) FROM main.hygiene_runtime"),
        "backends": ctx.one("SELECT COUNT(*) FROM main.backends"),
        "epochs": ctx.one("SELECT COUNT(*) FROM main.epochs"),
        "turn_leases": ctx.one("SELECT COUNT(*) FROM main.leases"),
        "lease_holders_not_carried": ctx.one("SELECT COUNT(*) FROM old.session_turn_leases"),
        "compression_locks_not_carried": ctx.one("SELECT COUNT(*) FROM old.compression_locks"),
        "hosted_room_rows": _hosted(ctx),
    }
    for name, n in counts.items():
        ctx.count(name, n)
    return counts
