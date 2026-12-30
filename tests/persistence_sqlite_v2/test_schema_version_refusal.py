"""A sqlite-v2 store at a schema version other than the code's is refused loudly on every path that can meet it.

No upgrade ladder exists between sqlite-v2 versions (``_ddl.SCHEMA_VERSION``), so the open (the schema step),
``migrate-store``'s forward and reverse paths, admin salvage and the profile-repair import each refuse such a store with
a message that names both versions and says what to do: nothing has been changed; to keep the sessions written since the
migration, roll back with the version that wrote the store and migrate again; only if they are not wanted, restore the
kept legacy backup with `--rollback restore` and migrate again. Salvage also refuses a source whose stamp it cannot read. The stores here are made by the
provider's own open at this version and then restamped, so they differ from a current store only in the stamp.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from persistence import PermanentStoreError, ProfileScope
from persistence.core.admin import SessionRecoverySourceError
from persistence.sqlite_v2 import SQLiteV2Backend, _ddl
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2ProfileRepairAdmin, V2StoreAdmin, _recovery
from persistence.sqlite_v2.migrate import MigrationRefused, _engine, _preflight
from persistence.sqlite_v2.migrate._layout import Layout

OLD = 100
FILES = ("state.db", "projections.db", "payloads.db")


def _says_what_to_do(text: str, found: str) -> None:
    assert f"schema version {found}" in text and f"schema version {_ddl.SCHEMA_VERSION}" in text, text
    _says_what_to_do_next(text)


def _says_what_to_do_next(text: str) -> None:
    assert "Nothing has been changed" in text and "--rollback reverse" in text and "migrate-store --rollback " \
        "restore" in text, text


def test_the_refusal_keeps_every_session_first_and_never_says_remove_or_delete():
    """The one refusal text, in this order: nothing changed and the files intact; to keep the sessions written since
    the migration, the writing version's rollback then a new migration; only if they are not wanted, the restore of
    the kept legacy backup and a new migration. It never tells an operator to remove or delete anything."""
    text = _ddl.version_refusal("state.db", OLD)
    parts = ["Nothing has been changed: the three sqlite-v2 files (state.db, projections.db, payloads.db) are intact",
             "To keep the sessions written since the migration, go back to the Hermes version that wrote this store, "
             "run its `hermes sessions migrate-store --rollback reverse` to rebuild the legacy store from it, then "
             "migrate again with this version",
             "Only if those sessions are not wanted, run `hermes sessions migrate-store --rollback restore`, which puts "
             "back the legacy backup migrate-store kept in state.db.pre-v2-<UTC>/ and keeps the three sqlite-v2 files "
             "in state.db.v2-retired-<UTC>/, then run `hermes sessions migrate-store` again"]
    at = [text.find(part) for part in parts]
    assert -1 not in at and at == sorted(at), (at, text)
    assert not re.search(r"remov|delet", text, re.IGNORECASE), text
    assert _ddl.version_refusal("state.db", None).endswith(text[text.index("; this Hermes"):])


def _store(home: Path, version: int = OLD) -> Path:
    """A store created by the provider's open, every file restamped to ``version`` and checkpointed into its header."""
    home.mkdir(parents=True, exist_ok=True)
    StoreHolder(home / "state.db").close()
    for name in FILES:
        with closing(sqlite3.connect(str(home / name), isolation_level=None)) as conn:
            conn.execute(f"PRAGMA user_version = {int(version)}")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home / "state.db"


def test_an_older_hermes_refuses_a_sqlite_v2_store_before_it_writes(tmp_path: Path):
    """Legacy's DDL passes over v2's ``schema_version`` table (``CREATE TABLE IF NOT EXISTS``) and fails on its first
    creating statement, whose name v2 holds as an index: the open raises and the file reads back unchanged. The same
    holds for legacy at the merge-base 1b3a531b3d73, the oldest build that can meet a v2 store (measured there)."""
    from persistence.sqlite._holder import StoreHolder as LegacyHolder

    db = tmp_path / "home" / "state.db"
    db.parent.mkdir()
    StoreHolder(db).close()

    def dump() -> list[str]:
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            return [*conn.iterdump(), *(str(conn.execute(f"PRAGMA {p}").fetchone()[0])
                                        for p in ("application_id", "user_version"))]

    before = dump()
    with pytest.raises(sqlite3.OperationalError, match="already an index named system_prompts"):
        LegacyHolder(db).close()
    assert dump() == before


def test_the_version_is_102_with_no_ladder():
    assert _ddl.SCHEMA_VERSION == 102
    assert {stamp.user_version for stamp in _ddl.STAMPS.values()} == {102}


def test_the_schema_step_refuses_a_store_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home")
    with pytest.raises(_ddl.StoreKindMismatch) as raised:
        StoreHolder(db)
    _says_what_to_do(str(raised.value), str(OLD))
    backend = SQLiteV2Backend({str(db.parent): db})
    try:
        store = backend.open(ProfileScope(profile_dir=db.parent, name="default"))
        with pytest.raises(PermanentStoreError, match=re.escape(f"schema version {OLD}")):
            store.ready()
    finally:
        backend.close()


def test_a_newer_store_is_refused_the_same_way(tmp_path: Path):
    with pytest.raises(_ddl.StoreKindMismatch) as raised:
        StoreHolder(_store(tmp_path / "home", version=_ddl.SCHEMA_VERSION + 1))
    _says_what_to_do(str(raised.value), str(_ddl.SCHEMA_VERSION + 1))


def test_migrate_store_forward_refuses_a_store_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home")
    with pytest.raises(MigrationRefused) as raised:
        _engine.migrate(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                        provider_of=lambda _home: "sqlite")
    assert raised.value.reason == "schema"
    _says_what_to_do(raised.value.detail, str(OLD))


def test_migrate_store_forward_does_not_call_a_store_at_another_version_migrated(tmp_path: Path):
    db = _store(tmp_path / "home")
    layout = Layout(db.parent)
    layout.migration_json.parent.mkdir(parents=True, exist_ok=True)
    layout.migration_json.write_text(json.dumps({"phase": "done"}))
    with pytest.raises(MigrationRefused) as raised:
        _engine.migrate(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                        provider_of=lambda _home: "sqlite-v2")
    assert raised.value.reason == "schema"
    _says_what_to_do(raised.value.detail, str(OLD))


def test_migrate_store_reverse_refuses_a_store_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home")
    with pytest.raises(MigrationRefused) as raised:
        _engine.rollback_reverse(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                                 provider_of=lambda _home: "sqlite-v2")
    assert raised.value.reason == "schema"
    _says_what_to_do(raised.value.detail, str(OLD))
    assert "--rollback restore" in raised.value.detail
    assert "the sessions written since the migration are not in it" in raised.value.detail
    assert not Layout(db.parent).rollback_json.exists()


def test_the_current_version_passes_the_migrate_store_check(tmp_path: Path):
    _preflight.v2_current(_store(tmp_path / "home", version=_ddl.SCHEMA_VERSION))


def test_salvage_refuses_a_source_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    with pytest.raises(SessionRecoverySourceError) as raised:
        V2StoreAdmin.recover_transcripts(db, out)
    _says_what_to_do(str(raised.value), str(OLD))
    assert not out.exists()


def test_salvage_refuses_a_source_whose_stamp_is_not_a_sqlite_v2_one(tmp_path: Path):
    db = _store(tmp_path / "home", version=_ddl.SCHEMA_VERSION)
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA application_id = 0")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    with pytest.raises(SessionRecoverySourceError) as raised:
        V2StoreAdmin.recover_transcripts(db, out)
    assert "does not carry the sqlite-v2 state.db stamp" in str(raised.value)
    assert "has no readable sqlite-v2 schema version" in str(raised.value)
    _says_what_to_do_next(str(raised.value))
    assert not out.exists()


def test_salvage_refuses_a_source_whose_stamp_cannot_be_read(tmp_path: Path):
    garbage = tmp_path / "state.db"
    garbage.write_bytes(b"\x00" * 4096)                 # not a SQLite header: every PRAGMA raises
    with closing(sqlite3.connect(str(garbage))) as conn:
        with pytest.raises(SessionRecoverySourceError) as raised:
            _recovery._check_source_stamp(conn, garbage)
    assert "has no readable sqlite-v2 schema version" in str(raised.value) and "its stamp: " in str(raised.value)


def test_the_profile_repair_import_refuses_a_store_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home")
    with pytest.raises(PermanentStoreError) as raised:
        V2ProfileRepairAdmin(db, read_only=False).import_moved_session({"session": {"id": "mv"}, "tables": {}}, profile_name="work")
    _says_what_to_do(str(raised.value), str(OLD))


def _restamp(path: Path, version: int) -> None:
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.execute(f"PRAGMA user_version = {int(version)}")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _done_ledger(home: Path) -> Layout:
    layout = Layout(home)
    layout.migration_json.parent.mkdir(parents=True, exist_ok=True)
    layout.migration_json.write_text(json.dumps({"phase": "done"}))
    return layout


def test_migrate_store_forward_refuses_one_sibling_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home", version=_ddl.SCHEMA_VERSION)
    _restamp(db.parent / "payloads.db", OLD)
    _done_ledger(db.parent)
    with pytest.raises(MigrationRefused) as raised:
        _engine.migrate(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                        provider_of=lambda _home: "sqlite-v2")
    assert raised.value.reason == "schema" and "payloads.db" in raised.value.detail
    _says_what_to_do(raised.value.detail, str(OLD))


def test_migrate_store_forward_tells_a_store_without_a_ledger_its_version_under_its_own_provider(tmp_path: Path):
    db = _store(tmp_path / "home")
    with pytest.raises(MigrationRefused) as raised:
        _engine.migrate(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                        provider_of=lambda _home: "sqlite-v2")
    assert raised.value.reason == "schema"
    _says_what_to_do(raised.value.detail, str(OLD))


def test_migrate_store_forward_refuses_before_it_moves_a_done_ledger_aside(tmp_path: Path):
    db = _store(tmp_path / "home")
    layout = _done_ledger(db.parent)
    with pytest.raises(MigrationRefused) as raised:
        _engine.migrate(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                        provider_of=lambda _home: "sqlite")
    assert raised.value.reason == "schema"
    assert json.loads(layout.migration_json.read_text()) == {"phase": "done"}


def test_migrate_store_forward_reads_a_version_still_in_the_wal(tmp_path: Path):
    """A young sqlite-v2 store whose stamp has not reached its main file yet: the open connection keeps the WAL."""
    home = tmp_path / "home"
    home.mkdir()
    stamp = _ddl.STAMPS["state.db"]
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as keep:
        keep.execute("PRAGMA journal_mode = WAL")
        keep.execute("PRAGMA wal_autocheckpoint = 0")
        keep.execute("CREATE TABLE t (x)")
        keep.execute(f"PRAGMA application_id = {stamp.application_id}")
        keep.execute(f"PRAGMA user_version = {OLD}")
        assert _preflight.application_id(home / "state.db") != stamp.application_id   # only in the WAL
        with pytest.raises(MigrationRefused) as raised:
            _engine.migrate(home, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                            provider_of=lambda _home: "sqlite")
    assert raised.value.reason == "schema"
    _says_what_to_do(raised.value.detail, str(OLD))


def test_migrate_store_reverse_refuses_one_sibling_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home", version=_ddl.SCHEMA_VERSION)
    _restamp(db.parent / "projections.db", OLD)
    with pytest.raises(MigrationRefused) as raised:
        _engine.rollback_reverse(db.parent, write_provider=lambda _name: None, reserve=lambda _home: nullcontext(),
                                 provider_of=lambda _home: "sqlite-v2")
    assert raised.value.reason == "schema" and "projections.db" in raised.value.detail
    assert not Layout(db.parent).rollback_json.exists()


def test_salvage_refuses_a_payloads_sibling_at_another_version(tmp_path: Path):
    db = _store(tmp_path / "home", version=_ddl.SCHEMA_VERSION)
    _restamp(db.parent / "payloads.db", OLD)
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    with pytest.raises(SessionRecoverySourceError) as raised:
        V2StoreAdmin.recover_transcripts(db, out)
    assert "payloads.db" in str(raised.value)
    _says_what_to_do(str(raised.value), str(OLD))
    assert not out.exists() and not out.with_name("payloads.db").exists()
