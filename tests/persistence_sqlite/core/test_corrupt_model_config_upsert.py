"""Recreating an existing session tolerates a corrupt stored model_config (#178947)."""

import json

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.mark.parametrize(
    ("stored", "incoming", "expected"),
    [
        ("{bad", {"foo": 1}, "{bad"),
        ("", {"foo": 1}, ""),
        (None, {"foo": 1}, json.dumps({"foo": 1})),
        ('{"foo": 1}', {"foo": 2}, '{"foo": 1}'),
        (
            '{"_reset_from": "old"}',
            {"foo": 1, "_delegate_from": "parent"},
            json.dumps({"foo": 1, "_reset_from": "old"}, separators=(",", ":")),
        ),
    ],
)
def test_existing_session_upsert_with_model_config(
    tmp_path, stored, incoming, expected
):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "sess-1", "cli")
        db._conn.execute(
            "UPDATE sessions SET model_config = ?, model = NULL WHERE id = ?",
            (stored, "sess-1"),
        )
        db._conn.commit()

        create_session(db, "sess-1", "cli", model="model-a", model_config=incoming)

        row = db._conn.execute(
            "SELECT model, model_config FROM sessions WHERE id = ?", ("sess-1",)
        ).fetchone()
        assert row[0] == "model-a"
        assert row[1] == expected
    finally:
        db.close()
