"""The two imports never copy a typed cell of ``turns`` or ``receipts`` as found (the rule ruled for salvage:
recompute, never refuse), because neither writes a turn or a receipt at all.

The profile move refuses a session that has turn or run ledger rows and its import writes only the tables of
``_IMPORT`` (no ``turns``, no ``receipts``); the session import writes a session, its origin, prefix, usage and
messages through the session writers. A payload that plants a turn and a receipt whose typed cells are out of step
with their bodies therefore lands no turn and no receipt. These tests pin that absence; they are not a proof of
recomputation, which neither import has a row to perform.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2ProfileRepairAdmin, _holders
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, TURN_TYPED, receipt_typed_text, turn_typed
# The store fixture (a fresh sqlite-v2 store handle).
from tests.persistence_sqlite_v2.test_stmt_budgets import store

PROMPT = "be brief"
# A turn whose body names platform "telegram" but whose typed cell says "api", and a creation receipt whose body
# names session "s-body" but whose typed owner cell says "s-cell".
PLANTED_TURN = {"id": "t-planted", "session_id": "mv", "ordinal": 1, "principal_id": "api", "request_id": "r1",
                "intent": "queue", "status": "queued", "payload_digest": "d", "admitted_at": 0.0,
                "payload_json": json.dumps({"native_text_v1": {"source": {"platform": "telegram"}}}), "p_platform": "api"}
PLANTED_RECEIPT = {"key": "create:planted", "kind": "create", "session_id": "mv", "created_at": 0.0,
                   "result_json": json.dumps({"session_id": "s-body"}), "r_session_id": "s-cell"}


@pytest.fixture(autouse=True)
def _patient_holder_scans(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_holders, "_DARWIN_SCAN_TIMEOUT_S", 60.0)


def _assert_no_ledger_row(conn: Any) -> None:
    # Neither import writes a turn or a receipt: there is no typed cell it could copy.
    assert conn.execute("SELECT (SELECT COUNT(*) FROM turns), (SELECT COUNT(*) FROM receipts)").fetchone() == (0, 0)


def test_the_planted_cells_are_out_of_step_with_their_bodies():
    turn_fill = turn_typed(json.loads(PLANTED_TURN["payload_json"]))[TURN_TYPED.index("p_platform")]
    receipt_fill = receipt_typed_text(PLANTED_RECEIPT["result_json"])[RECEIPT_TYPED.index("r_session_id")]
    assert (turn_fill, receipt_fill) == ("telegram", "s-body")
    assert turn_fill != PLANTED_TURN["p_platform"] and receipt_fill != PLANTED_RECEIPT["r_session_id"]


def test_the_profile_import_copies_no_typed_cell_as_found(tmp_path: Path):
    source = tmp_path / "home"
    source.mkdir()
    db = source / "state.db"
    StoreHolder(db).close()
    now = time.time()
    sha = hashlib.sha256(PROMPT.encode()).hexdigest()
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN")
        conn.execute("INSERT OR IGNORE INTO principals (id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT INTO sessions (id, owner_principal_id, created_via, created_at) VALUES ('mv', 'uid:1', "
                     "'cli', ?)", (now,))
        conn.execute("INSERT INTO session_origins (session_id, source, origin_text, updated_at) VALUES ('mv', 'cli', "
                     "'{}', ?)", (now,))
        conn.execute("INSERT INTO prefix_prompts (sha256, system_prompt) VALUES (?, ?)", (sha, PROMPT))
        conn.execute("INSERT INTO prefixes (sha256, system_prompt_sha256, model, created_at) VALUES (?, ?, 'm1', ?)",
                     ("a" * 64, sha, now))
        conn.execute("INSERT INTO messages (session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "VALUES ('mv', 1, 'prefix', ?, ?, 'prompt')", (now, "a" * 64))
        conn.execute("COMMIT")
    payload = V2ProfileRepairAdmin(db, read_only=False).export_session_for_move("mv")
    assert payload is not None
    payload["tables"]["turns"] = [dict(PLANTED_TURN)]
    payload["tables"]["receipts"] = [dict(PLANTED_RECEIPT)]
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target = target_dir / "state.db"
    StoreHolder(target).close()
    assert V2ProfileRepairAdmin(target, read_only=False).import_moved_session(payload, profile_name="work") == "imported"
    with closing(sqlite3.connect(str(target))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE id = 'mv'").fetchone() == (1,)
        _assert_no_ledger_row(conn)


def test_the_session_import_copies_no_typed_cell_as_found(store: Any):
    entry = {"id": "imp", "source": "cli", "system_prompt": PROMPT,
             "messages": [{"role": "user", "content": "hi", "timestamp": 1.0}],
             "turns": [dict(PLANTED_TURN, session_id="imp")],
             "receipts": [dict(PLANTED_RECEIPT, session_id="imp")]}
    result = store.maintenance.import_sessions([entry])
    assert result.ok and result.imported_ids == ("imp",), result
    store.holder().write(_assert_no_ledger_row)
