"""A corrupt ``sessions.model_config`` is decoded tolerantly like the rest of the session store instead of leaking
``JSONDecodeError`` or ``AttributeError`` through lineage validation and model switching."""

from __future__ import annotations

import json
import sqlite3

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.authority.bindings import local_session_id
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority import _runtime_picks
from persistence.sqlite.conversation._store.local_lineage import validate_local_lineage
from persistence.sqlite.conversation._store.sessions import create_session


def _reset_receipt(root: str, head: str) -> dict:
    return {
        "session_id": root,
        "profile_id": "default",
        "principal_id": "user-1",
        "request_id": "req-1",
        "entry": {"session_id": head},
        "lineage": [root, head],
    }


@pytest.mark.parametrize("bad_config", ["{bad", "[]", "null"])
def test_lineage_validation_refuses_corrupt_child_model_config(tmp_path, bad_config):
    database = StoreHolder(tmp_path / "state.db")
    try:
        root = local_session_id("default", "user-1", "req-1")
        head = "head-reset"
        create_session(database, root, source="cli")
        create_session(database, head, source="cli")
        assert database._conn is not None
        database._conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id=?", (root,))
        database._conn.execute(
            "UPDATE sessions SET parent_session_id=?, model_config=? WHERE id=?",
            (root, bad_config, head),
        )
        database._conn.commit()
        with database._read_ctx() as conn:
            with pytest.raises(AuthorityRefusal) as caught:
                validate_local_lineage(conn, _reset_receipt(root, head))
        assert caught.value.reason == "storage_unavailable"
    finally:
        database.close()


def test_lineage_validation_accepts_valid_reset_marker(tmp_path):
    database = StoreHolder(tmp_path / "state.db")
    try:
        root = local_session_id("default", "user-1", "req-1")
        head = "head-reset"
        create_session(database, root, source="cli")
        create_session(database, head, source="cli")
        assert database._conn is not None
        database._conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id=?", (root,))
        database._conn.execute(
            "UPDATE sessions SET parent_session_id=?, model_config=? WHERE id=?",
            (root, json.dumps({"_reset_from": root}), head),
        )
        database._conn.commit()
        with database._read_ctx() as conn:
            assert validate_local_lineage(conn, _reset_receipt(root, head)) == head
    finally:
        database.close()


def test_model_switch_tolerates_corrupt_model_config(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(
            "CREATE TABLE sessions(id TEXT PRIMARY KEY, model TEXT, model_config TEXT);"
            "CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT);"
        )
        conn.execute(
            "INSERT INTO sessions(id, model, model_config) VALUES(?, ?, ?)",
            ("target", "old-model", "{bad"),
        )
        monkeypatch.setattr(
            _runtime_picks,
            "_commit_policy",
            lambda holder, conn, session_id, prepared: ({"target": "target"}, 1),
        )
        prepared = {
            "policy": {
                "model": "new-model",
                "config_json": json.dumps({"model": {"provider": "p2"}}),
            },
            "snapshot": {"receipt": {}, "target": "target"},
        }

        _runtime_picks.model_in_transaction(None, conn, "session", {}, prepared)

        row = conn.execute("SELECT model, model_config FROM sessions WHERE id='target'").fetchone()
        assert row["model"] == "new-model"
        assert json.loads(row["model_config"]) == {"provider": "p2"}
    finally:
        conn.close()
