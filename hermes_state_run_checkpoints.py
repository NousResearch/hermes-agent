"""SessionDB mixin for ``run_checkpoints``: durable resume points for an
interrupted run (proposal R, slice 1).

A checkpoint says WHERE a run can be resumed from. Its id is derived from the
run id and the slot, never from the sequence in which calls happen, so
replaying the same slot rewrites the row it owns instead of accumulating
duplicates — the lesson taken from LangGraph's deterministic ``interrupt_id``.

The rows carry no FK to sessions on purpose, for the same reason
``audit_events`` does not: a checkpoint may outlive a pruned session, and the
resume path decides what to do with it.

This slice is the storage surface only. No run loop writes to it yet.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from typing import Any, Optional

CHECKPOINT_ID_PREFIX = "rcp_"

# A checkpoint carries the pending step's context (prompt, pending tool spec,
# ...). One megabyte is far past any real resume point and small enough that a
# runaway payload cannot fill the state db.
MAX_CHECKPOINT_STATE_BYTES = 1_048_576

CHECKPOINT_STATUSES = ("resumable", "resumed", "abandoned")

_CHECKPOINT_COLUMNS = (
    "checkpoint_id, run_id, slot, session_id, status, step, resume_count, state,"
    " created_at, updated_at"
)


def checkpoint_id_for(run_id: str, slot: str) -> str:
    """Deterministic id for a (run, slot) pair.

    Same pair -> same id, always. Different slot or run -> different id. The
    id never depends on wall-clock time nor on how many checkpoints came
    before, so a replayed step lands on the row it owns.
    """
    material = f"{run_id}\x00{slot}".encode()
    return CHECKPOINT_ID_PREFIX + hashlib.sha256(material).hexdigest()[:32]


class SessionRunCheckpointMixin:
    """run_checkpoints read/write. Writers take ``self._lock``; readers use
    ``flush_for_read`` + ``_read_one``/``_read_all`` like every other mixin."""

    def save_run_checkpoint(
        self,
        *,
        run_id: str,
        slot: str,
        state: dict[str, Any],
        session_id: Optional[str] = None,
        status: str = "resumable",
        step: int = 0,
    ) -> str:
        """Upsert the checkpoint of (run_id, slot) and return its id.

        The upsert keeps ``resume_count``: a replayed step rewrites the state
        of the row it owns and the counter keeps counting the resumes.
        """
        if not run_id or not slot:
            raise ValueError("run_id and slot are required")
        if status not in CHECKPOINT_STATUSES:
            raise ValueError(f"unknown checkpoint status: {status}")
        try:
            payload = json.dumps(state, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"checkpoint state must be JSON serialisable: {exc}") from exc
        if len(payload.encode("utf-8")) > MAX_CHECKPOINT_STATE_BYTES:
            raise ValueError("checkpoint state is too large")
        checkpoint_id = checkpoint_id_for(run_id, slot)
        now = time.time()
        with self._lock:
            if self._conn is None:
                raise RuntimeError("session database is closed")
            self._conn.execute(
                "INSERT INTO run_checkpoints (checkpoint_id, run_id, slot, session_id,"
                " status, step, resume_count, state, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,0,?,?,?)"
                " ON CONFLICT(checkpoint_id) DO UPDATE SET"
                "  session_id=excluded.session_id, status=excluded.status,"
                "  step=excluded.step, state=excluded.state,"
                "  updated_at=excluded.updated_at",
                (
                    checkpoint_id,
                    run_id,
                    slot,
                    session_id,
                    status,
                    int(step),
                    payload,
                    now,
                    now,
                ),
            )
        return checkpoint_id

    def load_run_checkpoint(self, checkpoint_id: str) -> Optional[dict[str, Any]]:
        """One checkpoint by id, or None when it is unknown."""
        self.flush_for_read()
        try:
            row = self._read_one(
                f"SELECT {_CHECKPOINT_COLUMNS} FROM run_checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            )
        except sqlite3.OperationalError as exc:
            # Read-only open on a store written before the table existed: the
            # table lands on the next writable open via executescript(SCHEMA_SQL).
            if "no such table" in str(exc):
                return None
            raise
        return _checkpoint_row(row)

    def list_run_checkpoints(
        self,
        *,
        run_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Checkpoints, newest first, optionally filtered by run or session."""
        self.flush_for_read()
        clauses: list[str] = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(int(limit), 1000)))
        try:
            rows = self._read_all(
                f"SELECT {_CHECKPOINT_COLUMNS} FROM run_checkpoints{where}"
                " ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                tuple(params),
            )
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []
            raise
        return [_checkpoint_row(row) for row in rows]

    def latest_resumable_checkpoint(self, run_id: str) -> Optional[dict[str, Any]]:
        """The newest checkpoint of a run that has not been resumed yet."""
        self.flush_for_read()
        try:
            row = self._read_one(
                f"SELECT {_CHECKPOINT_COLUMNS} FROM run_checkpoints"
                " WHERE run_id = ? AND status = 'resumable'"
                " ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                (run_id,),
            )
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return None
            raise
        return _checkpoint_row(row)

    def mark_run_checkpoint_resumed(self, checkpoint_id: str) -> bool:
        """Flag a checkpoint as taken. Returns False when it is unknown."""
        with self._lock:
            if self._conn is None:
                return False
            try:
                cursor = self._conn.execute(
                    "UPDATE run_checkpoints SET status='resumed',"
                    " resume_count=resume_count+1, updated_at=?"
                    " WHERE checkpoint_id=?",
                    (time.time(), checkpoint_id),
                )
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return False
                raise
            return bool(cursor.rowcount)


def _checkpoint_row(row) -> Optional[dict[str, Any]]:
    """Row -> dict with the state decoded back into Python."""
    if row is None:
        return None
    data = dict(row)
    raw = data.get("state")
    try:
        data["state"] = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        data["state"] = {}
    return data


def persist_pending_approval(session_key: str, pending: dict[str, Any]) -> Optional[str]:
    """Persist a queued pending approval as a resumable checkpoint.

    The in-memory approval queue dies with the process; this row does not.
    The slot is the pattern the user has to answer for, so re-queueing the
    same question lands on the same row instead of piling up duplicates.
    """
    from persistence_assembly import open_persistence, profile_scope

    pattern_key = str(pending.get("pattern_key") or "pending")
    state = {"kind": "pending_approval", "session_key": session_key}
    state.update({k: v for k, v in pending.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))})
    _handle = open_persistence(profile_scope())
    db = _handle._bound_store().holder()
    try:
        return db.save_run_checkpoint(
            run_id=session_key,
            slot=pattern_key,
            state=state,
            session_id=session_key,
            status="resumable",
        )
    finally:
        _handle.close()
