"""Authority family: the registered statements of ``authority/``, ``workers/`` and ``admin/``
name neither ``session_aliases`` nor a segment column (``segment``, ``from_segment``, ``origin_segment``), the
statements that existed only for aliases are gone, and the two admin paths alias data can enter by (salvage and the
profile-repair move) refuse a source holding any, naming what they found, before anything is written. The table and
the columns stay in the DDL until the wave closes, so the refusals are shown on stores that hold them.
"""

from __future__ import annotations

import importlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.core.admin import SessionRecoverySourceError
from persistence.sqlite_v2 import sql_registry
from tests.persistence_sqlite_v2 import test_admin_v2 as admin_v2
from tests.persistence_sqlite_v2.test_admin_v2 import _admin, _patient_holder_scans, _raw, _repair, _seed, _store

# The fixture of ``test_admin_v2``, bound here so this module's tests resolve it.
db = admin_v2.db

for _module in ("authority._shared", "authority.coordination", "authority._bindings_lineage", "authority._runtime_ends",
                "authority.bindings", "workers._core", "workers._delegations", "workers._session", "workers.executions",
                "admin._recovery", "admin.profile_repair"):
    importlib.import_module(f"persistence.sqlite_v2.{_module}")

# A whole word, so an index name such as ``messages_prefix_segment`` is not a column.
_ALIAS_OR_SEGMENT = re.compile(r"\bsession_aliases\b|\b(?:from_|origin_)?segment\b")

REWRITTEN = (
    # authority/_shared.py: the conversation key and the four turn-lease statements built from its fragment
    "authority.conversation_key",
    "coordination.turn_lease.expires_at", "coordination.turn_lease.refresh", "coordination.turn_lease.release",
    "coordination.turn_lease.claim_read",
    # authority/_bindings_lineage.py
    "bindings.origin_chat", "bindings.moved_receipts", "bindings.node_end_reason", "bindings.handoff.lane",
    # authority/_runtime_ends.py
    "runtime.archived",
    # authority/bindings.py
    "bindings.target_has_history", "bindings.boot_ids",
    # workers/_core.py
    "workers.core.run", "workers.core.target", "workers.core.move",
    # workers/_delegations.py
    "workers.delegations.origin",
    # workers/_session.py
    "workers.session.live_run", "workers.session.wrote",
    # workers/executions.py
    "workers.exec.insert", "workers.exec.parent_profile", "workers.exec.usage",
    # admin/profile_repair.py
    "admin.profile.sever", "admin.profile.move.automations", "admin.profile.move.insert.links",
    "admin.profile.move.insert.messages", "admin.profile.move.insert.usage", "admin.profile.move.title_taken",
)
# Statements that existed only for alias rows: gone with their callers.
DELETED = (
    # admin/_recovery.py
    "admin.recover.read.session_aliases", "admin.recover.write.session_aliases",
    # admin/profile_repair.py
    "admin.profile.move.aliases", "admin.profile.move.insert.session_aliases",
)


@pytest.mark.parametrize("name", REWRITTEN)
def test_the_statement_names_no_alias_table_and_no_segment_column(name: str) -> None:
    sql = sql_registry.get(name).sql
    assert _ALIAS_OR_SEGMENT.search(sql) is None, sql


@pytest.mark.parametrize("name", DELETED)
def test_the_alias_only_statement_is_gone(name: str) -> None:
    with pytest.raises(KeyError):
        sql_registry.get(name)


def test_the_lane_handoff_compares_a_member_as_before(db: Path) -> None:
    """``bindings.handoff.lane`` without the alias arm: a numeric member of ?2 still names the text id ``'1'``."""
    _seed(db, "src", key="agent:main:telegram:dm:9")
    _seed(db, "1")
    lane = sql_registry.get("bindings.handoff.lane").sql
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        assert conn.execute(lane, ("src", "[1]", 0.0)).rowcount == 1
    assert _raw(db, "SELECT session_key FROM session_origins WHERE session_id = '1'") == [("agent:main:telegram:dm:9",)]


def _loose(db: Path, sql: str, params: tuple = ()) -> None:
    """One write with foreign keys off, on a raw connection: a hand-made store's segment column and value."""
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute(sql, params)


# ------------------------------------------------------------------ admin salvage


@pytest.mark.parametrize(("table", "sql"), [
    ("messages.segment", "INSERT INTO messages (session_id, seq, kind, created_at, prefix_sha256, prefix_cause, "
                         "segment) SELECT 's1', 9, 'prefix', 0, sha256, 'prompt', 'ghost' FROM prefixes LIMIT 1"),
    ("usage.segment", "INSERT INTO usage (session_id, segment, entry, at) VALUES ('s1', 'ghost', 'call', 0)"),
    ("links.from_segment", "UPDATE links SET from_segment = 'ghost' WHERE session_id = 's2'"),
    ("runs.origin_segment", "INSERT INTO runs (id, kind, session_id, origin_session_id, origin_segment, status, "
                            "owner_epoch, generation, adoption_digest, created_at, updated_at, ended_at) "
                            "VALUES ('r1', 'compute', 's1', 's1', 'ghost', 'terminal', 1, 0, 'd', 0, 0, 0)"),
])
def test_salvage_refuses_a_source_holding_a_segment_value_whose_alias_is_lost(tmp_path: Path, db: Path, table: str,
                                                                              sql: str) -> None:
    """A source at this version whose table was given a segment column by hand (no store this code builds has one)."""
    _seed(db, "s1", messages=3)
    _seed(db, "s2", parent="s1")
    name, column = table.split(".")
    _loose(db, f"ALTER TABLE {name} ADD COLUMN {column} TEXT")
    _loose(db, sql)
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    with pytest.raises(SessionRecoverySourceError,
                       match=rf"holds session alias data: 1 non-NULL {re.escape(table)} value\(s\)\."):
        _admin(db).recover_transcripts(db, out)
    assert not out.exists()


def test_salvage_finds_a_segment_column_whatever_its_case() -> None:
    from persistence.sqlite_v2.admin import _recovery

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE t (id INTEGER, SEGMENT TEXT, From_Segment TEXT)")
        conn.execute("INSERT INTO t VALUES (1, 'a', NULL), (2, 'b', 'c')")
        held: dict[str, int] = {}
        assert _recovery._count(conn.execute("SELECT * FROM t"), "t", held) == 2
    assert held == {"t.SEGMENT": 2, "t.From_Segment": 1}


def test_salvage_of_a_source_without_alias_data_is_complete(tmp_path: Path, db: Path) -> None:
    _seed(db, "s1", messages=3)
    _seed(db, "s2", parent="s1")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    report = _admin(db).recover_transcripts(db, out)
    assert report["complete"] is True and report["verified"] is True
    assert "session_aliases" not in report["copy"] and "session_aliases" not in report["inspection"]["tables"]
    assert _raw(out, "SELECT COUNT(*) FROM links") == [(1,)]


# ------------------------------------------------------------------ profile-repair move


def _payload(db: Path, *, title: str | None = None) -> dict:
    _seed(db, "mv", key="agent:work:telegram:dm:7", messages=3, blob=b"z" * 90_000, title=title)
    payload = _repair(db).export_session_for_move("mv")
    assert payload is not None
    return payload


@pytest.mark.parametrize("carried", ["alias", "messages.segment", "links.from_segment", "usage.segment"])
def test_the_import_refuses_a_payload_carrying_alias_data(tmp_path: Path, db: Path, carried: str) -> None:
    payload = _payload(db)
    tables = payload["tables"]
    if carried == "alias":
        tables["session_aliases"] = [{"alias": "mv-seg", "session_id": "mv", "kind": "segment", "first_seq": 2,
                                      "created_at": 0.0, "title": None, "title_source": None}]
        named = r"1 session_aliases row\(s\)"
    else:
        table, column = carried.split(".")
        rows = tables[table] or [{"session_id": "mv", "kind": "branch", "from_session_id": "elsewhere",
                                  "from_seq": None, "created_at": 0.0}]
        rows[0][column] = "mv-seg"
        tables[table] = rows
        named = rf"1 non-NULL {re.escape(carried)} value\(s\)"
    target = _store(tmp_path / "target")
    with pytest.raises(ValueError, match=rf"^The moved session mv holds session alias data: {named}\. .*nothing was "
                                         r"imported"):
        _repair(target).import_moved_session(payload, profile_name="work")
    assert _raw(target, "SELECT COUNT(*) FROM sessions") == [(0,)]
    assert _raw(target.with_name("payloads.db"), "SELECT COUNT(*) FROM payloads") == [(0,)]


def test_the_export_reads_automations_by_a_text_subject_as_before(db: Path) -> None:
    """``admin.profile.move.automations`` without the alias arm: a text id names its subject, a number names none."""
    _seed(db, "1")
    _raw(db, "INSERT INTO automations (subject, kind, state_text, updated_at) VALUES ('1', 'goal', '{}', 0)")
    sql = sql_registry.get("admin.profile.move.automations").sql
    with closing(sqlite3.connect(str(db))) as conn:
        assert [row[0] for row in conn.execute(sql, ("1",))] == ["1"]
        assert conn.execute(sql, (1,)).fetchall() == []


def test_the_import_reads_each_table_of_the_payload_once(tmp_path: Path, db: Path) -> None:
    """A caller-built payload whose rows are one-shot iterables imports them: the refusal and the insert read one
    snapshot, so a row checked is the row inserted."""
    payload = _payload(db)
    tables = {table: iter(rows) for table, rows in payload["tables"].items()}
    target = _store(tmp_path / "target")
    assert _repair(target).import_moved_session({**payload, "tables": tables}, profile_name="work") == "imported"
    assert _raw(target, "SELECT input_tokens FROM usage WHERE session_id = 'mv'") == [(7,)]
    assert _repair(target).count_messages_all("mv") == 4


def test_a_session_without_alias_data_moves_as_before(tmp_path: Path, db: Path) -> None:
    """The door ``hermes sessions repair-profiles`` uses: export, import, settle, delete, on a source with no alias
    data; an empty alias list from an older export is accepted."""
    payload = _payload(db, title="Shared")
    assert "session_aliases" not in payload["tables"]
    assert {row.get("segment") for row in payload["messages"]} == {None}
    target = _store(tmp_path / "target")
    _seed(target, "resident", title="Shared")
    older = {**payload, "tables": {**payload["tables"], "session_aliases": []}}
    assert _repair(target).import_moved_session(older, profile_name="work") == "imported"
    assert _repair(target).import_moved_session(payload, profile_name="work") == "present"
    assert _repair(target).count_messages_all("mv") == _repair(db).count_messages_all("mv") == 4
    assert _raw(target, "SELECT title FROM sessions WHERE id = 'mv'") == [("Shared (mv)",)]
    assert _raw(target, "SELECT profile_name FROM session_origins WHERE session_id = 'mv'") == [("work",)]
    assert _raw(target, "SELECT input_tokens FROM usage WHERE session_id = 'mv'") == [(7,)]
    assert _raw(target, "PRAGMA foreign_key_check") == []
    assert _repair(db).delete_moved_session("mv") is True
