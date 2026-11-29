"""Profile-local definitions and atomic run checkpoints."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from .graph import identifier, json_text, parse

_TERMINAL = frozenset({"completed", "failed", "cancelled", "interrupted"})
_SCHEMA = """
CREATE TABLE IF NOT EXISTS definitions (id TEXT PRIMARY KEY, document TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, workflow TEXT NOT NULL, status TEXT NOT NULL,
    wake REAL, created REAL NOT NULL, state TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_history ON runs (workflow, created DESC);
CREATE INDEX IF NOT EXISTS runs_pending ON runs (status, wake);
"""


class Conflict(ValueError):
    """The requested transition no longer applies."""


class Store:
    def __init__(self, home: Path):
        self.root = home / "workflows"
        self.path = self.root / "workflows.sqlite3"

    @contextmanager
    def _db(self, write=False):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
        conn = sqlite3.connect(self.path)
        try:
            conn.executescript(_SCHEMA)
            if write:
                conn.execute("BEGIN IMMEDIATE")
            with conn:
                yield conn
        finally:
            conn.close()

    def definitions(self) -> list:
        if not self.path.exists():
            return []
        with self._db() as conn:
            return [json.loads(row[0]) for row in conn.execute("SELECT document FROM definitions ORDER BY id")]

    def save(self, doc: dict) -> dict:
        parse(doc)
        with self._db(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO definitions VALUES (?, ?)", (doc["id"], json_text(doc)))
        return doc

    def delete(self, workflow: str) -> None:
        identifier(workflow)
        with self._db(write=True) as conn:
            if not conn.execute("DELETE FROM definitions WHERE id=?", (workflow,)).rowcount:
                raise KeyError(workflow)

    def admit(self, workflow: str, payload, source: str, delivery: str | None = None) -> tuple[dict, bool]:
        identifier(workflow)
        json_text(payload)
        run_id = (hashlib.sha256(json_text([source, delivery]).encode()).hexdigest() if delivery
                  else uuid.uuid4().hex)
        with self._db(write=True) as conn:
            found = conn.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
            if found is not None:
                return json.loads(found[0]), False
            found = conn.execute("SELECT document FROM definitions WHERE id=?", (workflow,)).fetchone()
            if found is None:
                raise KeyError(workflow)
            now = time.time()
            state = {"id": run_id, "workflow": workflow, "definition": json.loads(found[0]),
                     "status": "queued", "source": source, "payload": payload, "nodes": {},
                     "created": now, "updated": now, "wake": None, "control": None}
            conn.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                         (run_id, workflow, "queued", None, now, json_text(state, 100 * 1024 * 1024)))
            return state, True

    def read(self, run_id: str) -> dict:
        identifier(run_id)
        with self._db() as conn:
            return self._read(conn, run_id)

    @staticmethod
    def _read(conn, run_id: str) -> dict:
        found = conn.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
        if found is None:
            raise KeyError(run_id)
        return json.loads(found[0])

    def change(self, run_id: str, update) -> dict:
        identifier(run_id)
        with self._db(write=True) as conn:
            state = self._read(conn, run_id)
            update(state)
            state["updated"] = time.time()
            conn.execute("UPDATE runs SET status=?, wake=?, state=? WHERE id=?",
                         (state["status"], state["wake"], json_text(state, 100 * 1024 * 1024), run_id))
            return state

    def history(self, workflow: str) -> list:
        identifier(workflow)
        if not self.path.exists():
            return []
        with self._db() as conn:
            return [{"id": run_id, "status": status, "created": created}
                    for run_id, status, created in conn.execute(
                        "SELECT id,status,created FROM runs WHERE workflow=? ORDER BY created DESC LIMIT 50",
                        (workflow,))]

    def pending(self, *, recover_running=True) -> list[str]:
        if not self.path.exists():
            return []
        with self._db() as conn:
            return [row[0] for row in conn.execute(
                "SELECT id FROM runs WHERE status='queued' OR (status='running' AND ?) "
                "OR (status='waiting' AND wake<=?) ORDER BY created LIMIT 100",
                (recover_running, time.time()))]

    def has_pending_work(self) -> bool:
        if not self.path.exists():
            return False
        with self._db() as conn:
            return conn.execute(
                "SELECT 1 FROM runs WHERE status IN ('queued','running') OR (status='waiting' AND wake IS NOT NULL) LIMIT 1"
            ).fetchone() is not None

    def request(self, run_id: str, action: str, step: str | None = None) -> dict:
        def change(state):
            if state["status"] in _TERMINAL:
                raise Conflict("This run has ended")
            if action in ("approve", "reject"):
                row = state["nodes"].get(step)
                if not row or row["status"] != "approval":
                    raise Conflict("This step is no longer awaiting a decision")
                decision = "approved" if action == "approve" else "rejected"
                row.update(status="done", port=decision, output={"decision": decision}, finished=time.time())
                if state["status"] == "waiting":
                    state.update(status="queued", wake=None)
            elif action == "resume" and state["status"] == "paused":
                state.update(status="queued", wake=None, control=None)
            elif action == "pause" and state["status"] in ("queued", "waiting", "running"):
                if state["status"] == "running":
                    state["control"] = "pause"
                else:
                    state.update(status="paused", wake=None)
            elif action == "cancel":
                if state["status"] == "running":
                    state["control"] = "cancel"
                else:
                    state.update(status="cancelled", wake=None, control=None)
            else:
                raise Conflict("This action is unavailable for the current run state")
        return self.change(run_id, change)
