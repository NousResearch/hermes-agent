"""Forward steps for the authority ledgers, in run order before ``state_meta``:

- ``ledger_plan``: ``w.res``, one row per ``gateway.admission.result.v1.`` key in legacy rowid order (keys only, never
  the values) with its admission and whether that admission is live (``live``), tombstoned (``tomb``) or neither
  (``orphan``, kept verbatim by ``state_meta``).
- ``admission_results`` (chunked over ``w.res``, at most ``RESULT_CHUNK`` results per chunk, one value read at a
  time): a live or tombstoned result up to ``SPILL_BYTES`` is kept inline in ``w.res.text`` (the turn's
  ``result_text``); a larger one goes to ``pl.payloads`` as the provider stores a spilled result
  (``application/json``, sha256 of the UTF-8 bytes), its sha kept in ``w.res.sha``. A value that is no JSON has no
  reader on either side and is left out of both (counted).
- ``turns``: one turn per ``session_admissions`` row: ``ordinal`` the legacy seq, ``session_id`` the root of the
  target segment, ``admitted_at`` the target segment's start plus seq microseconds (legacy stores no admission time;
  the reverse reads the segment back from it), ``settled_at`` the same on a terminal row, ``started_at`` the claim's
  start as legacy stored it (NULL where legacy has no such column), the result inline or by sha; ``transcript_mark`` (a legacy ``messages.id``) the id of the entry of the session's newest legacy row at or below it
  (0 when it has none), so the same rows of the session lie above it. ``store.admission_seq`` is the highest legacy
  admission sequence ever allocated (``sqlite_sequence``, else the largest seq), so later admissions stay above every
  boundary ``state_meta`` carries.
- ``delegations``: ``async_delegations`` column for column; an owner execution no carried run holds is NULL.

``meta_key`` is ``state_meta``'s branch for the ledger key families (``_ledgers``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from ..conversation._parts import SPILL_BYTES
from ..ddl.state import RECEIPT_PATHS, RECEIPT_TYPED, TURN_PATHS, TURN_TYPED, duplicated_member, receipt_typed_text, turn_typed
from . import _ledgers as lg
from ._runner import Ctx
from .errors import MigrationRefused

__all__ = ["RESULT_CHUNK", "meta_key", "results_bounds", "results_chunk", "step_delegations", "step_ledger_plan",
           "step_turns"]

# Results per chunk: on the snapshot they average 120 KB, so a chunk commits about 8 MB.
RESULT_CHUNK = 64

_RES_DDL = ("CREATE TABLE IF NOT EXISTS w.res(rank INTEGER PRIMARY KEY, old_rowid INTEGER NOT NULL,"
            " admission_id TEXT NOT NULL, kind TEXT NOT NULL, sha TEXT, text TEXT)")
_DELEGATION_COLUMNS = (
    "id, owner_run_id, parent_session_id, origin_route, origin_session_id, origin_ui_session_id, state,"
    " delivery_state, delivery_attempts, delivery_claim, delivery_claimed_at, delivered_at, owner_pid,"
    " owner_started_at, task_text, event_text, result_text, dispatched_at, completed_at, updated_at")


def _table(ctx: Ctx, name: str) -> bool:
    return bool(ctx.one("SELECT EXISTS(SELECT 1 FROM old.sqlite_master WHERE type = 'table' AND name = ?)", (name,)))


def _tombstoned(ctx: Ctx) -> set[str]:
    """Admission ids whose legacy tombstone has its typed form (``_ledgers.tombstone``)."""
    out = set()
    for (value,) in ctx.conn.execute("SELECT value FROM old.state_meta WHERE substr(key, 1, ?) = ?",
                                     (len(lg.ADMISSION_PREFIX), lg.ADMISSION_PREFIX)):
        if (row := lg.tombstone(value)) is not None:
            out.add(row["admission_id"])
    return out


def step_ledger_plan(ctx: Ctx) -> dict[str, int]:
    c = ctx.conn
    c.execute(_RES_DDL)
    c.execute("DELETE FROM w.res")
    live = {r[0] for r in c.execute("SELECT admission_id FROM old.session_admissions")} \
        if _table(ctx, "session_admissions") else set()
    tombs = _tombstoned(ctx)
    n = len(lg.RESULT_PREFIX)
    rows = c.execute("SELECT rowid, substr(key, ?) FROM old.state_meta WHERE substr(key, 1, ?) = ? ORDER BY rowid",
                     (n + 1, n, lg.RESULT_PREFIX)).fetchall()
    c.executemany("INSERT INTO w.res(rank, old_rowid, admission_id, kind) VALUES (?, ?, ?, ?)",
                  [(rank, rowid, aid, "live" if aid in live else "tomb" if aid in tombs else "orphan")
                   for rank, (rowid, aid) in enumerate(rows, 1)])
    kinds = dict(c.execute("SELECT kind, COUNT(*) FROM w.res GROUP BY kind").fetchall())
    counts = {f"admission_results_{k}": kinds.get(k, 0) for k in ("live", "tomb", "orphan")}
    for name, value in counts.items():
        ctx.count(name, value)
    return counts


def results_bounds(ctx: Ctx) -> tuple[int, int]:
    return 1, int(ctx.one("SELECT COALESCE(MAX(rank), 0) FROM w.res"))


def results_chunk(ctx: Ctx, lo: int, hi: int) -> dict[str, int]:
    """Results ``[lo, hi]`` of ``w.res``: inline text, or the body into payloads.db; each value read on its own."""
    c = ctx.conn
    out = {"admission_results_inline": 0, "admission_result_payloads": 0, "admission_result_bytes": 0,
           "admission_results_not_json": 0}
    for rank, rowid in c.execute("SELECT rank, old_rowid FROM w.res WHERE rank BETWEEN ? AND ? AND kind != 'orphan'"
                                 " ORDER BY rank", (lo, hi)).fetchall():
        (value,) = c.execute("SELECT value FROM old.state_meta WHERE rowid = ?", (rowid,)).fetchone()
        if value is None or lg.decoded(value) is None and value.strip() != "null":
            c.execute("UPDATE w.res SET kind = 'orphan' WHERE rank = ?", (rank,))
            out["admission_results_not_json"] += 1
            continue
        data = value.encode("utf-8", "surrogatepass")
        out["admission_result_bytes"] += len(data)
        if len(data) <= SPILL_BYTES:
            c.execute("UPDATE w.res SET text = ? WHERE rank = ?", (value, rank))
            out["admission_results_inline"] += 1
            continue
        sha = hashlib.sha256(data).hexdigest()
        c.execute("INSERT OR IGNORE INTO pl.payloads (sha256, size, media_type, encoding, data, created_at)"
                  " VALUES (?, ?, 'application/json', 'identity', ?, ?)", (sha, len(data), data, ctx.now))
        c.execute("UPDATE w.res SET sha = ? WHERE rank = ?", (sha, rank))
        out["admission_result_payloads"] += 1
    return out


def refuse_duplicated(text: Optional[str], paths: tuple, where: str) -> None:
    """A body a typed column is filled from may not hold a member on the column's path more than once: the decode
    keeps the last, SQLite's path reads keep the first, and which one the store meant is not guessed (guide R5 b)."""
    if text is not None and (member := duplicated_member(text, paths)) is not None:
        raise MigrationRefused("unsupported", (
            f"{where} holds the member {member!r} more than once, and a typed column of this schema reads it; "
            "which value is meant cannot be decided. Edit that body in the legacy store so the member appears "
            "once, then run migrate-store again"))


def refuse_invalid_payloads(conn: Any, store: Any) -> None:
    """Before any write: a legacy admission the ``turns`` step carries (its target a legacy session) whose payload is
    not valid JSON by ``json_valid``, the CHECK ``turns.payload_json`` holds, is refused by admission id with the
    payload's length and sha256 (never its text). ``conn`` is a read-only connection on the legacy ``store``."""
    if not conn.execute("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table'"
                        " AND name = 'session_admissions')").fetchone()[0]:
        return
    carried = ("FROM session_admissions a WHERE NOT json_valid(a.payload_json)"
               " AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = a.target_session_id)")
    # The payload is read as its stored bytes: a TEXT cell that is not UTF-8 is never decoded (a decode error would
    # carry its text).
    first = conn.execute(f"SELECT a.admission_id, CAST(a.payload_json AS BLOB) {carried} ORDER BY a.seq LIMIT 1").fetchone()
    if first is None:
        return
    admission, payload = first
    data = bytes(payload or b"")
    more = conn.execute(f"SELECT COUNT(*) {carried}").fetchone()[0] - 1
    others = f" ({more} other admission payload(s) are not valid JSON either)" if more else ""
    raise MigrationRefused("unsupported", (
        f"{store} holds the admission {admission!r} whose payload is not valid JSON ({len(data)} bytes, sha256 "
        f"{hashlib.sha256(data).hexdigest()}){others}; the sqlite-v2 schema holds only JSON there, and this Hermes "
        "cannot tell what that payload meant. The store was not changed. The migration "
        "refuses this store until that row's payload_json in session_admissions holds valid JSON: repair it in the "
        "legacy store, or, if that admission is not wanted, take it out of the legacy store after keeping a copy "
        "of the store"))


def _decoded_typed(fill: Any, text: Optional[str], where: str) -> tuple:
    """``fill(text)``, or a refusal naming ``where`` when this Hermes cannot decode the body: its typed columns cannot
    be filled, and an absent body is not what it holds."""
    try:
        return fill(text)
    except (ValueError, RecursionError) as exc:
        raise MigrationRefused("unsupported", (
            f"{where} holds a body this Hermes cannot decode ({type(exc).__name__}), so the typed columns of this "
            "schema cannot be filled from it. Repair that body in the legacy store (keep a copy of it), then run "
            "migrate-store again")) from exc


def _fill_turns(ctx: Ctx) -> None:
    """The typed columns of every carried turn, from a decoded-key reading of its payload (``json.loads``: the last of
    duplicated members), as the provider fills them at write (``turn_typed``)."""
    rows = []
    for rowid, turn, payload in ctx.conn.execute("SELECT rowid, id, payload_json FROM main.turns"):
        refuse_duplicated(payload, TURN_PATHS, f"the payload of admission {turn!r}")
        rows.append((*_decoded_typed(lambda text: turn_typed(json.loads(text)), payload,
                                     f"the payload of admission {turn!r}"), rowid))
    ctx.conn.executemany(f"UPDATE main.turns SET {', '.join(c + ' = ?' for c in TURN_TYPED)} WHERE rowid = ?", rows)


def _marks(ctx: Ctx) -> None:
    """Each carried ``transcript_mark`` as the id of the entry of the newest legacy row of the turn's session at or
    below it (``w.ent`` by legacy id), 0 when the session holds none."""
    if "transcript_mark" not in {r[1] for r in ctx.conn.execute("PRAGMA old.table_info(session_admissions)")}:
        return
    marked = ctx.conn.execute("SELECT a.admission_id, t.session_id, a.transcript_mark FROM old.session_admissions a"
                              " JOIN main.turns t ON t.id = a.admission_id WHERE a.transcript_mark IS NOT NULL"
                              " ORDER BY a.seq").fetchall()
    if not marked:
        return
    ctx.conn.execute("CREATE INDEX IF NOT EXISTS w.ent_sess_old ON ent(sess, old_id) WHERE old_id IS NOT NULL")
    ctx.conn.executemany("UPDATE main.turns SET transcript_mark = COALESCE((SELECT ent_id FROM w.ent WHERE sess = ?2"
                         " AND old_id IS NOT NULL AND old_id <= ?3 ORDER BY old_id DESC LIMIT 1), 0) WHERE id = ?1",
                         [tuple(r) for r in marked])


def step_turns(ctx: Ctx) -> dict[str, int]:
    if not _table(ctx, "session_admissions"):
        return {"turns": 0}
    # A store whose gateway has not reconciled the claim clock lacks it (legacy ``READER_OPTIONAL_COLUMNS``).
    started = "a.started_at" if "started_at" in {
        r[1] for r in ctx.conn.execute("PRAGMA old.table_info(session_admissions)")} else "NULL"
    ctx.conn.execute(f"""
        INSERT INTO main.turns (id, session_id, ordinal, principal_id, request_id, intent, status, outcome,
          payload_json, payload_digest, owner_epoch, generation, result_sha256, result_text, admitted_at, settled_at,
          started_at)
        SELECT a.admission_id, g.sess, a.seq, a.principal_id, a.request_id, a.intent, a.status, a.outcome,
               a.payload_json, a.payload_digest, a.owner_epoch, a.generation, r.sha, r.text,
               g.started_at + a.seq * 1e-6, CASE WHEN a.status = 'terminal' THEN g.started_at + a.seq * 1e-6 END,
               {started}
        FROM old.session_admissions a JOIN w.seg g ON g.seg_id = a.target_session_id
        LEFT JOIN w.res r ON r.admission_id = a.admission_id AND r.kind = 'live'
        ORDER BY a.seq""")
    _fill_turns(ctx)
    _marks(ctx)
    ctx.conn.execute(
        "UPDATE main.store SET admission_seq = MAX(COALESCE((SELECT MAX(seq) FROM old.session_admissions), 0), COALESCE("
        "(SELECT seq FROM old.sqlite_sequence WHERE name = 'session_admissions'), 0)) WHERE singleton = 1")
    counts = {
        "turns": ctx.one("SELECT COUNT(*) FROM main.turns"),
        # sqlite-v2 keeps no per-turn lineage: a turn a compression moved has a longer one.
        "turn_lineage_not_kept": ctx.one(
            "SELECT COUNT(*) FROM old.session_admissions WHERE lineage_json IS NOT json_array(target_session_id)"),
        "admissions_orphan": ctx.one(
            "SELECT COUNT(*) FROM old.session_admissions WHERE target_session_id NOT IN (SELECT seg_id FROM w.seg)"),
    }
    for name, value in counts.items():
        ctx.count(name, value)
    return counts


def step_delegations(ctx: Ctx) -> dict[str, int]:
    if not _table(ctx, "async_delegations"):
        return {"delegations": 0}
    ctx.conn.execute(f"""
        INSERT INTO main.delegations ({_DELEGATION_COLUMNS})
        SELECT delegation_id, CASE WHEN owner_execution_id IN (SELECT id FROM main.runs) THEN owner_execution_id END,
               parent_session_id, origin_session, origin_session_id, origin_ui_session_id, state, delivery_state,
               delivery_attempts, delivery_claim, delivery_claimed_at,
               CASE WHEN delivery_state = 'delivered' THEN COALESCE(delivered_at, completed_at, updated_at)
                    ELSE delivered_at END, owner_pid, owner_started_at,
               task_json, event_json, result_json, dispatched_at, completed_at, updated_at
        FROM old.async_delegations ORDER BY delegation_id""")
    counts = {
        "delegations": ctx.one("SELECT COUNT(*) FROM main.delegations"),
        # The FK holds only a carried run; the dispatching execution is gone.
        "delegation_owner_run_gone": ctx.one(
            "SELECT COUNT(*) FROM old.async_delegations WHERE owner_execution_id IS NOT NULL"
            " AND owner_execution_id NOT IN (SELECT id FROM main.runs)"),
    }
    for name, value in counts.items():
        ctx.count(name, value)
    return counts


# ── the ledger keys of the state_meta step ──


def _implied_identities(ctx: Ctx, rows: list[tuple[int, str, Optional[str]]]) -> dict[str, str]:
    """The identity keys the typed tombstones imply, with their values."""
    if "implied" not in ctx.extra:
        out: dict[str, str] = {}
        for _rowid, key, value in rows:
            if key.startswith(lg.ADMISSION_PREFIX) and (row := lg.tombstone(value)) is not None:
                implied, text = lg.identity_entry(row)
                out[implied] = text
        ctx.extra["implied"] = out
    return ctx.extra["implied"]


def _receipt(ctx: Ctx, key: str, kind: str, at: float, *, principal: Any = None, session: Any = None,
             request: Any = None, digest: Any = None, result: Optional[str] = None, expiring: int = 0) -> None:
    # The typed columns from a decoded-key reading of the result (``json.loads``), as the provider fills them.
    refuse_duplicated(result, RECEIPT_PATHS, f"the receipt {key!r}")
    typed = _decoded_typed(receipt_typed_text, result, f"the receipt {key!r}")
    ctx.conn.execute("INSERT OR REPLACE INTO main.receipts (key, kind, principal_id, session_id, request_id, digest,"
                     f" result_json, expiring, created_at, {', '.join(RECEIPT_TYPED)})"
                     f" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, {', '.join('?' * len(RECEIPT_TYPED))})",
                     (key, kind, principal if isinstance(principal, str) else None,
                      session if isinstance(session, str) else None, request if isinstance(request, str) else None,
                      digest if isinstance(digest, str) else None, result, expiring, at, *typed))


def residual(ctx: Ctx, key: str, value: str, at: float) -> str:
    """Keep ``key`` verbatim in ``state_meta``, stamped ``at`` (first-stored order is the rowid order)."""
    ctx.conn.execute("INSERT INTO main.state_meta (key, value, updated_at) VALUES (?, ?, ?)"
                     " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value, at))
    return "state_meta_verbatim"


def _result(ctx: Ctx, key: str, rowid: int, at: float) -> str:
    kind = ctx.one("SELECT kind FROM w.res WHERE old_rowid = ?", (rowid,))
    if kind != "orphan":
        return "state_meta_admission_results"
    (value,) = ctx.conn.execute("SELECT value FROM old.state_meta WHERE rowid = ?", (rowid,)).fetchone()
    return residual(ctx, key, value, at)


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _tombstone(ctx: Ctx, key: str, value: str, at: float) -> str:
    row = lg.tombstone(value)
    if row is None:
        return residual(ctx, key, value, at)
    found = ctx.conn.execute("SELECT text, sha FROM w.res WHERE admission_id = ? AND kind = 'tomb'",
                             (row["admission_id"],)).fetchone()
    text, sha = (found[0], found[1]) if found is not None else (None, None)
    _receipt(ctx, lg.TOMBSTONE_KEY + row["admission_id"], "turn_tombstone", _number(row.get("retired_at")) or at,
             principal=row["principal_id"], session=row["target_session_id"], request=row["request_id"],
             digest=row.get("payload_digest"), result=lg.tombstone_record(row, value, result_text=text,
                                                                          result_sha256=sha))
    return "state_meta_turn_tombstones"


def _retired(ctx: Ctx, key: str, value: str, at: float) -> str:
    fence = lg.retired_receipt(value)
    if fence is None:
        return residual(ctx, key, value, at)
    sid = key[len(lg.RETIRED_PREFIX):]
    _receipt(ctx, lg.RETIRED_KEY + sid, "retired_session", _number(fence.get("retired_at")) or at, session=sid,
             result=value, expiring=1 if fence.get("expires") else 0)
    return "state_meta_receipts"


def meta_key(ctx: Ctx, rows: list[tuple[int, str, Optional[str]]], rowid: int, key: str, value: Optional[str],
             at: float) -> Optional[str]:
    """Carry one ledger-family key; the counter it bumps, or None when ``key`` is no ledger family."""
    if key.startswith(lg.RESULT_PREFIX):
        return _result(ctx, key, rowid, at)
    if value is not None and key.startswith(lg.API_DECLARED_PREFIX):
        _receipt(ctx, lg.DECLARED_KEY + key[len(lg.API_DECLARED_PREFIX):], "declared_key", at, session=value)
        return "state_meta_receipts"
    kept = next((p for p in lg.KEPT_RECEIPTS if key.startswith(p)), None)
    if value is not None and kept is not None:
        (receipt, kind), name, row = lg.KEPT_RECEIPTS[kept], key[len(kept):], lg.decoded(value)
        row = row if isinstance(row, dict) else {}
        _receipt(ctx, receipt + name, kind, _number(row.get("retired_at")) or at, digest=row.get("adoption_digest"),
                 session=name if kind in ("bind", "deferred_pick") else row.get("session_id"), result=value)
        return "state_meta_receipts"
    if not key.startswith(lg.CARRIED_PREFIXES):
        return None
    if value is None:
        return "state_meta_null_value_dropped"
    if key.startswith(lg.ADMISSION_PREFIX):
        return _tombstone(ctx, key, value, at)
    if key.startswith(lg.IDENTITY_PREFIX):
        if _implied_identities(ctx, rows).get(key) == value:
            return "state_meta_implied"
        return residual(ctx, key, value, at)
    if key.startswith(lg.RETIRED_PREFIX):
        return _retired(ctx, key, value, at)
    if key.startswith(lg.MUTATION_PREFIX):
        if (receipt := lg.mutation_receipt(value)) is None:
            return residual(ctx, key, value, at)
        result = json.loads(receipt[1])
        _receipt(ctx, key, "mutation", at, session=result.get("session_id"), digest=receipt[0], result=receipt[1])
        return "state_meta_receipts"
    if (local := lg.local_receipt(value)) is None:
        return residual(ctx, key, value, at)
    owner = key[len(lg.LOCAL_POLICY_PREFIX):]
    _receipt(ctx, lg.CREATE_KEY + owner, "create", at, principal=local.get("principal_id"), session=owner,
             request=local.get("request_id"), result=value)
    return "state_meta_receipts"
