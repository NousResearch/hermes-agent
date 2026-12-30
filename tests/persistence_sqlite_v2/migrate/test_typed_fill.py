"""The forward migration fills the typed columns from a decoded-key reading of each carried body, as the provider fills
them at write (P2 A2)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite_v2.conversation._session_listing import _LOCAL_RECEIPTS
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, TURN_TYPED, receipt_typed_text, turn_typed
from persistence.sqlite_v2.migrate import _fwd_ledgers
from persistence.sqlite_v2.migrate import _ledgers as lg
from persistence.sqlite_v2.migrate.errors import MigrationRefused

from .conftest import legacy_home, stage

# sessions.local_receipts at the stack this change starts from: the path read of the receipt bodies.
_PATH_READ = """SELECT k.key, d.key, d.id, d.type,
       CASE WHEN d.key = 'lineage' AND d.type = 'array' AND json_array_length(d.value) >= 2 THEN d.value END
FROM receipts k CROSS JOIN json_each(k.result_json) d
WHERE k.key >= 'create:' AND k.key < 'create;' AND k.kind = 'create' AND d.key IN ('session_id', 'lineage')"""


def test_each_carried_turn_has_the_typed_columns_of_its_payload(migrated):
    _backup, layout = migrated
    with closing(sqlite3.connect(layout.staged("state.db"))) as v2:
        rows = v2.execute(f"SELECT payload_json, {', '.join(TURN_TYPED)} FROM turns").fetchall()
    assert len(rows) > 2
    assert [tuple(columns) for _payload, *columns in rows] == [turn_typed(json.loads(r[0])) for r in rows]


def test_each_carried_receipt_has_the_typed_columns_of_its_result(migrated):
    _backup, layout = migrated
    with closing(sqlite3.connect(layout.staged("state.db"))) as v2:
        rows = v2.execute(f"SELECT result_json, {', '.join(RECEIPT_TYPED)} FROM receipts").fetchall()
    assert len(rows) > 2 and any(r[1] is not None or r[2] is not None for r in rows)
    assert [tuple(columns) for _result, *columns in rows] == [receipt_typed_text(r[0]) for r in rows]


def _local(home):
    with closing(sqlite3.connect(home / "state.db")) as conn:
        return conn.execute("SELECT key, value FROM state_meta WHERE substr(key, 1, ?) = ? LIMIT 1",
                            (len(lg.LOCAL_POLICY_PREFIX), lg.LOCAL_POLICY_PREFIX)).fetchone()


def _plant(home, key: str, value: str) -> None:
    with closing(sqlite3.connect(home / "state.db")) as conn:
        assert conn.execute("UPDATE state_meta SET value = ? WHERE key = ?", (value, key)).rowcount == 1
        conn.commit()


def test_a_lineage_holding_a_number_beyond_the_real_range_is_read_after_migration(tmp_path):
    """A creation receipt whose lineage holds 1e400 keeps its owner and its lineage through the migration, and the
    typed read answers as the path read did on the same migrated store (review F3: one member that Python cannot
    re-encode never empties the other columns, nor reads as an absent body)."""
    home = legacy_home(tmp_path)
    key, value = _local(home)
    owner = key[len(lg.LOCAL_POLICY_PREFIX):]
    planted = json.dumps({**json.loads(value), "session_id": owner, "lineage": "@"}).replace(
        '"lineage": "@"', f'"lineage": [1e400, "{owner}", "x"]')
    _plant(home, key, planted)
    _backup, layout = stage(home)
    with closing(sqlite3.connect(layout.staged("state.db"))) as v2:
        typed = {row[0]: row[1:] for row in v2.execute(_LOCAL_RECEIPTS)}
        path = {row[0]: row[4] for row in v2.execute(_PATH_READ) if row[1] == "lineage"}
    assert typed["create:" + owner][0] == owner
    assert typed["create:" + owner][1] == path["create:" + owner] == f'[1e400,"{owner}","x"]'
    assert json.loads(typed["create:" + owner][1]) == [float("inf"), owner, "x"]


def test_a_receipt_this_hermes_cannot_decode_is_refused_by_its_key(tmp_path, monkeypatch):
    """A body whose decode fails is refused at migration by its key, never carried with empty typed columns (review
    F3). No legacy writer stores such a body (the legacy readers decode each one); the fill is made to fail here."""
    home = legacy_home(tmp_path)

    def undecodable(text):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(_fwd_ledgers, "receipt_typed_text", undecodable)
    with pytest.raises(MigrationRefused, match=r"^unsupported: the receipt '[^']+' holds a body this Hermes cannot decode \(RecursionError\)"):
        stage(home)


def test_the_provider_reads_no_undecodable_body_as_absent():
    with pytest.raises(ValueError):
        receipt_typed_text("{not json")
    assert receipt_typed_text(None) == (None,) * len(RECEIPT_TYPED)
