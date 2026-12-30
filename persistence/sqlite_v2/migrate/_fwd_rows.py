"""Forward steps for the row families carried column for column into their typed sqlite-v2 tables:

- ``runs`` (before ``delegations``, whose owner run it resolves): ``worker_executions`` to ``runs`` (the session the
  execution's legacy session became; legacy keeps no run times, so ``created_at`` is the session's start,
  ``updated_at`` its last activity, ``ended_at`` of a terminal run its end, else that activity), each owner epoch the
  legacy ``runtime_epoch`` singleton no longer names added to ``epochs`` (``routes`` stamps the current one), and
  ``worker_receipts`` to ``run_receipts``: a result up to ``SPILL_BYTES`` inline, a larger one into payloads.db as the
  provider spills it (a read result under ``READ_RESULT_MEDIA``, else ``application/json``).
- ``subagents``: ``resumable_subagents`` to ``subagents``, ``owed`` and ``unit_id`` read from each record.
- ``deliveries``: ``delivery_obligations`` to the address-keyed ``deliveries`` rows (``platform`` set, no turn, no
  subscription); legacy's ``attempting`` is ``sending``.
- ``tool_attempts``: each legacy attempt onto the entry its request row became (``w.ent`` by legacy id); an attempt
  whose request row was not carried is left out and counted.
- ``topics``: ``telegram_dm_topic_mode`` and ``telegram_dm_topic_bindings`` to ``topic_modes`` and ``topic_bindings``
  (a pre-profile table's rows under ``'default'``, as main's own upgrade moves them; a binding whose session is gone is
  left behind, as that upgrade leaves it).

A row the target table's constraints refuse (a value outside its vocabulary, a record that is no JSON) is left out and
counted; M16 then fails, so such a store is refused at the checks rather than migrated short.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..authority._subagents import record_columns
from ..conversation._parts import SPILL_BYTES
from ..workers._core import ADMISSION_WORKER_PREFIX, READ_RESULT_MEDIA
from ._runner import Ctx

__all__ = ["IMPORT_EPOCH_INSTANCE", "OBLIGATION_STATE", "remapped_result", "step_deliveries", "step_runs",
           "step_subagents", "step_topics"]

#: The ``instance_id`` of an epoch added for an owner epoch legacy no longer records.
IMPORT_EPOCH_INSTANCE = "legacy-import"
#: Legacy obligation state -> sqlite-v2 delivery state.
OBLIGATION_STATE = {"pending": "pending", "attempting": "sending", "delivered": "delivered", "failed": "failed",
                    "abandoned": "abandoned"}
_SUBAGENT_STATES = "('running', 'claimed', 'resumable', 'completed', 'stopped', 'superseded', 'expired')"


def _columns(ctx: Ctx, table: str) -> frozenset[str]:
    return frozenset(r[1] for r in ctx.conn.execute(f"PRAGMA old.table_info({table})"))


def _counted(ctx: Ctx, counts: dict[str, int]) -> dict[str, int]:
    for name, n in counts.items():
        ctx.count(name, n)
    return counts


def _receipt_cells(ctx: Ctx, text: str) -> tuple[Any, Any]:
    """``(result_text, result_sha256)`` of a receipt result, its body spilled to payloads.db past ``SPILL_BYTES``."""
    data = text.encode("utf-8", "surrogatepass")
    if len(data) <= SPILL_BYTES:
        return text, None
    try:
        decoded = json.loads(text)
    except ValueError:
        decoded = None
    media = READ_RESULT_MEDIA if isinstance(decoded, dict) and ("messages" in decoded or "session" in decoded) \
        else "application/json"
    sha = hashlib.sha256(data).hexdigest()
    ctx.conn.execute("INSERT OR IGNORE INTO pl.payloads (sha256, size, media_type, encoding, data, created_at)"
                     " VALUES (?, ?, ?, 'identity', ?, ?)", (sha, len(data), media, data, ctx.now))
    return None, sha


def _title_candidate(text: str) -> Any:
    """A refused title's candidate, which the provider names on the receipt (``stamp_title_candidate``)."""
    if '"title_candidate"' not in text:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    candidate = value.get("title_candidate") if isinstance(value, dict) else None
    return candidate if isinstance(candidate, str) else None


def _row_ids(value: Any, out: set[int]) -> None:
    """Every message id ``value`` names under a ``_row_id`` or ``_absorbed_row_ids`` key, at any depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "_row_id" and type(item) is int:
                out.add(item)
            elif key == "_absorbed_row_ids" and isinstance(item, list):
                out.update(i for i in item if type(i) is int)
            else:
                _row_ids(item, out)
    elif isinstance(value, list):
        for item in value:
            _row_ids(item, out)


def _renamed(value: Any, ids: dict[int, int]) -> Any:
    """``value`` with each message id it names moved to its migrated entry id (a row no entry carries: none)."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "_row_id" and type(item) is int:
                out[key] = ids.get(item)
            elif key == "_absorbed_row_ids" and isinstance(item, list):
                out[key] = [ids[i] for i in item if type(i) is int and i in ids]
            else:
                out[key] = _renamed(item, ids)
        return out
    if isinstance(value, list):
        return [_renamed(item, ids) for item in value]
    return value


def remapped_result(text: str, lookup: Any) -> str:
    """A receipt result with the message ids it names (``_row_id``, ``_absorbed_row_ids``: a write's annotations, a
    read's rows) moved through ``lookup`` (ids -> {old: new}), re-encoded as the provider encodes a result; any other
    result verbatim."""
    if '"_row_id"' not in text and '"_absorbed_row_ids"' not in text:
        return text
    try:
        value = json.loads(text)
    except ValueError:
        return text
    named: set[int] = set()
    _row_ids(value, named)
    return json.dumps(_renamed(value, lookup(sorted(named))), ensure_ascii=True, allow_nan=False)


def _entry_ids(ctx: Ctx, ids: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        out.update(ctx.conn.execute(f"SELECT old_id, ent_id FROM w.ent WHERE old_id IN ({', '.join('?' * len(chunk))})",
                                    chunk).fetchall())
    return out


def step_runs(ctx: Ctx) -> dict[str, int]:
    if not _columns(ctx, "worker_executions"):
        return {"runs": 0}
    c = ctx.conn
    receipts_table = bool(_columns(ctx, "worker_receipts"))
    c.execute("INSERT OR IGNORE INTO main.epochs (epoch, instance_id, started_at)"
              " SELECT DISTINCT owner_epoch, ?, ? FROM old.worker_executions WHERE owner_epoch > 0 ORDER BY 1",
              (IMPORT_EPOCH_INSTANCE, ctx.now))
    # The claim origin is the first parent a publication moved the execution from (legacy reads it from its first
    # ``worker_assignment`` receipt); an admission worker names its turn by its id.
    origin = """(SELECT g2.sess FROM w.seg g2 WHERE g2.seg_id = (
                   SELECT CASE WHEN json_valid(r.result_json)
                               THEN json_extract(r.result_json, '$.worker_assignment.parent') END AS parent
                   FROM old.worker_receipts r WHERE r.execution_id = e.execution_id AND parent IS NOT NULL
                   ORDER BY r.sequence LIMIT 1))""" if receipts_table else "NULL"
    prefix = ADMISSION_WORKER_PREFIX
    c.execute(f"""INSERT INTO main.runs (id, kind, session_id, origin_session_id, origin_turn_id, status, owner_epoch,
                    generation, adoption_digest, last_sequence, created_at, updated_at, ended_at)
                  SELECT e.execution_id, e.kind, g.sess, {origin},
                         (SELECT t.id FROM main.turns t WHERE substr(e.execution_id, 1, {len(prefix)}) = '{prefix}'
                            AND t.id = substr(e.execution_id, {len(prefix) + 1})),
                         e.status, e.owner_epoch, e.generation, e.adoption_digest, e.last_sequence,
                         COALESCE(s.started_at, ?1), COALESCE(s.last_activity_at, s.started_at, ?1),
                         CASE WHEN e.status = 'terminal'
                              THEN COALESCE(s.ended_at, s.last_activity_at, s.started_at, ?1) END
                  FROM old.worker_executions e JOIN w.seg g ON g.seg_id = e.session_id
                  JOIN old.sessions s ON s.id = e.session_id
                  WHERE e.owner_epoch > 0 AND e.last_sequence >= 0
                    AND e.kind IN ('cron', 'child', 'compute', 'kanban')
                    AND e.status IN ('registered', 'running', 'unknown', 'terminal')
                  ORDER BY e.execution_id""", (ctx.now,))
    receipts = spilled = 0
    if receipts_table:
        # One receipt at a time: a history of large results never sits in memory whole.
        for run_id, sequence, digest, text in c.execute(
                """SELECT r.execution_id, r.sequence, r.payload_digest, r.result_json
                   FROM old.worker_receipts r JOIN main.runs u ON u.id = r.execution_id
                   WHERE r.sequence > 0 ORDER BY r.execution_id, r.sequence"""):
            text = remapped_result(text, lambda ids: _entry_ids(ctx, ids))
            inline, sha = _receipt_cells(ctx, text)
            c.execute("INSERT INTO main.run_receipts (run_id, sequence, payload_digest, result_text, result_sha256,"
                      " title_candidate) VALUES (?, ?, ?, ?, ?, ?)", (run_id, sequence, digest, inline, sha,
                                                                       _title_candidate(text)))
            receipts += 1
            spilled += sha is not None
    legacy_receipts = ctx.one("SELECT COUNT(*) FROM old.worker_receipts") if _columns(ctx, "worker_receipts") else 0
    return _counted(ctx, {
        "runs": ctx.one("SELECT COUNT(*) FROM main.runs"),
        "runs_dropped": ctx.one("SELECT COUNT(*) FROM old.worker_executions") - ctx.one("SELECT COUNT(*) FROM main.runs"),
        "run_epochs_added": ctx.one("SELECT COUNT(*) FROM main.epochs WHERE instance_id = ?", (IMPORT_EPOCH_INSTANCE,)),
        "run_receipts": receipts,
        "run_receipts_spilled": spilled,
        "run_receipts_dropped": legacy_receipts - receipts,
    })


def step_subagents(ctx: Ctx) -> dict[str, int]:
    if not _columns(ctx, "resumable_subagents"):
        return {"subagents": 0}
    ctx.conn.execute(f"""
        INSERT INTO main.subagents (id, state, pinned, stop_cause, owner_pid, owner_started_at, record_text,
          created_at, updated_at, expires_at)
        SELECT subagent_id, state, pinned, stop_cause, owner_pid, owner_started_at, record_json, created_at,
               updated_at, expires_at
        FROM old.resumable_subagents
        WHERE state IN {_SUBAGENT_STATES} AND pinned IN (0, 1) AND (stop_cause IS NULL OR stop_cause = 'gateway_shutdown')
          AND json_valid(record_json) AND (owner_started_at IS NULL OR typeof(owner_started_at) = 'integer')
        ORDER BY subagent_id""")
    # ``owed`` and ``unit_id`` as the provider fills them at a write, 500 records at a time. A record that does not
    # decode, or whose unit_id the column cannot hold, keeps the defaults: M16 compares every row with its record and
    # refuses the store.
    after = None
    while rows := ctx.conn.execute("SELECT id, record_text FROM main.subagents WHERE ?1 IS NULL OR id > ?1"
                                   " ORDER BY id LIMIT 500", (after,)).fetchall():
        for sid, text in rows:
            try:
                ctx.conn.execute("UPDATE main.subagents SET owed = COALESCE(?1 AND ?2, 0), unit_id = ?3 WHERE id = ?4",
                                 (*record_columns(json.loads(text), strict=False), sid))
            except (ValueError, UnicodeError, RecursionError):
                continue
        after = rows[-1][0]
    n = ctx.one("SELECT COUNT(*) FROM main.subagents")
    return _counted(ctx, {"subagents": n,
                          "subagents_dropped": ctx.one("SELECT COUNT(*) FROM old.resumable_subagents") - n})


def step_deliveries(ctx: Ctx) -> dict[str, int]:
    columns = _columns(ctx, "delivery_obligations")
    if not columns:
        return {"obligations": 0}
    states = " ".join(f"WHEN '{old}' THEN '{new}'" for old, new in OBLIGATION_STATE.items())
    profile = "o.adapter_profile" if "adapter_profile" in columns else "NULL"
    routing = "o.routing_metadata" if "routing_metadata" in columns else "NULL"
    ctx.conn.execute(f"""
        INSERT INTO main.deliveries (id, session_key, platform, chat_id, thread_id, content, state, attempts,
          owner_pid, owner_started_at, last_error, adapter_profile, routing_metadata, created_at, updated_at)
        SELECT o.obligation_id, o.session_key, o.platform, o.chat_id, o.thread_id, o.content,
               CASE o.state {states} END, o.attempts, o.owner_pid, o.owner_started_at, o.last_error, {profile},
               {routing}, o.created_at, o.updated_at
        FROM old.delivery_obligations o
        WHERE o.state IN ({', '.join(repr(s) for s in OBLIGATION_STATE)}) AND o.attempts >= 0
        ORDER BY o.obligation_id""")
    n = ctx.one("SELECT COUNT(*) FROM main.deliveries")
    return _counted(ctx, {"obligations": n,
                          "obligations_dropped": ctx.one("SELECT COUNT(*) FROM old.delivery_obligations") - n})


def step_tool_attempts(ctx: Ctx) -> dict[str, int]:
    if not _columns(ctx, "tool_attempts"):
        return {"tool_attempts": 0}
    ctx.conn.execute("CREATE INDEX IF NOT EXISTS w.ent_old ON ent(old_id) WHERE old_id IS NOT NULL")
    ctx.conn.execute("""
        INSERT INTO main.tool_attempts (message_id, call_uid, attempt_uid)
        SELECT e.ent_id, t.call_uid, t.attempt_uid
        FROM old.tool_attempts t JOIN w.ent e ON e.old_id = t.request_row
        ORDER BY 1, 2, 3""")
    n = ctx.one("SELECT COUNT(*) FROM main.tool_attempts")
    return _counted(ctx, {"tool_attempts": n,
                          "tool_attempts_dropped": ctx.one("SELECT COUNT(*) FROM old.tool_attempts") - n})


def _profile(columns: frozenset[str], alias: str) -> str:
    return f"{alias}.profile_name" if "profile_name" in columns else "'default'"


def step_topics(ctx: Ctx) -> dict[str, int]:
    c, counts = ctx.conn, {}
    modes = _columns(ctx, "telegram_dm_topic_mode")
    if modes:
        optional = {col: (f"m.{col}" if col in modes else "NULL") for col in (
            "has_topics_enabled", "allows_users_to_create_topics", "capability_checked_at", "intro_message_id",
            "pinned_message_id")}
        c.execute(f"""
            INSERT INTO main.topic_modes (profile_name, chat_id, user_id, enabled, has_topics_enabled,
              allows_users_to_create_topics, capability_checked_at, intro_message_id, pinned_message_id,
              activated_at, updated_at)
            SELECT {_profile(modes, 'm')}, CAST(m.chat_id AS TEXT), CAST(m.user_id AS TEXT), m.enabled,
                   {optional['has_topics_enabled']}, {optional['allows_users_to_create_topics']},
                   {optional['capability_checked_at']}, CAST({optional['intro_message_id']} AS TEXT),
                   CAST({optional['pinned_message_id']} AS TEXT), m.activated_at, m.updated_at
            FROM old.telegram_dm_topic_mode m
            WHERE m.enabled IN (0, 1) AND COALESCE({optional['has_topics_enabled']}, 0) IN (0, 1)
              AND COALESCE({optional['allows_users_to_create_topics']}, 0) IN (0, 1)
            ORDER BY 1, 2""")
        counts["topic_modes"] = ctx.one("SELECT COUNT(*) FROM main.topic_modes")
        counts["topic_modes_dropped"] = ctx.one("SELECT COUNT(*) FROM old.telegram_dm_topic_mode") \
            - counts["topic_modes"]
    bindings = _columns(ctx, "telegram_dm_topic_bindings")
    if bindings:
        mode = "b.managed_mode" if "managed_mode" in bindings else "'auto'"
        c.execute(f"""
            INSERT INTO main.topic_bindings (profile_name, chat_id, thread_id, user_id, session_key, session_id,
              managed_mode, linked_at, updated_at)
            SELECT {_profile(bindings, 'b')}, CAST(b.chat_id AS TEXT), CAST(b.thread_id AS TEXT),
                   CAST(b.user_id AS TEXT), b.session_key, g.sess, {mode}, b.linked_at, b.updated_at
            FROM old.telegram_dm_topic_bindings b JOIN w.seg g ON g.seg_id = b.session_id
            WHERE {mode} IN ('auto', 'restored')
            ORDER BY 1, 2, 3""")
        counts["topic_bindings"] = ctx.one("SELECT COUNT(*) FROM main.topic_bindings")
        counts["topic_bindings_session_gone"] = ctx.one(
            "SELECT COUNT(*) FROM old.telegram_dm_topic_bindings WHERE session_id NOT IN (SELECT seg_id FROM w.seg)")
        counts["topic_bindings_dropped"] = ctx.one("SELECT COUNT(*) FROM old.telegram_dm_topic_bindings") \
            - counts["topic_bindings"] - counts["topic_bindings_session_gone"]
    return _counted(ctx, counts or {"topic_modes": 0})
