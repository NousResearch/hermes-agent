"""The admin verbs on a sqlite-v2 store at another schema version.

F3: ``recover(inspect_only=True)`` agrees with the real recover: a source the recover refuses before it writes (its
schema version, a segment value) is reported not recoverable, the refusal's whole message in ``errors``. F4:
``repair_schema`` tells a sound store at another version from a damaged one and answers the version refusal, naming no
salvage; a damaged store keeps today's message.

Limits: every store "at another version" here is a file this Hermes wrote with ``user_version`` stamped to 100 (no
file written by version 100 code). The segment-column source is a current-version file with a ``segment`` column added
by hand: no file this version writes has one. Every refusal text is compared against the function that makes it,
called, never against a literal; the one literal is today's damaged message, pinned unchanged.

The first two tests are the X7 reviewer's (``x7-review/evidence/tests/test_x7_f3_f4_admin_other_version.py``), every
assertion kept; the rest are added.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.core.admin import SessionRecoverySourceError
from persistence.sqlite_v2 import _ddl
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2StoreAdmin, _recovery
from tests.persistence_sqlite_v2.test_admin_v2 import _wreck

FILES = ("state.db", "projections.db", "payloads.db")
# Today's answer for a damaged record file (``_doctor.py`` at d52b610c), kept byte for byte.
_DAMAGED = ("{} is damaged; schema repair rebuilds only projections.db. Salvage the transcripts with "
            "`hermes sessions recover --source <state.db> --output <new-path>`")


def _stamp(home: Path, version: int, files=FILES) -> None:
    for name in files:
        with closing(sqlite3.connect(str(home / name), isolation_level=None)) as c:
            c.execute(f"PRAGMA user_version = {version}")
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    StoreHolder(home / "state.db").close()
    return home


@pytest.fixture
def v100_home(tmp_path):
    home = _home(tmp_path)
    _stamp(home, 100)
    return home


def _recover_refusal(source: Path, out: Path) -> str | None:
    out.mkdir(exist_ok=True)
    try:
        _recovery.recover(source, out / "state.db")
    except SessionRecoverySourceError as e:
        return str(e)
    return None


# ------------------------------------------------------------------ the reviewer's two tests, as published

def test_inspect_only_agrees_with_recover(v100_home, tmp_path):
    out = tmp_path / "out"
    rep = _recovery.recover(v100_home / "state.db", out / "state.db", inspect_only=True)
    out.mkdir()
    refused = None
    try:
        _recovery.recover(v100_home / "state.db", out / "state.db")
    except SessionRecoverySourceError as e:
        refused = str(e)
    print("inspect-only recoverable:", rep["recoverable"], "| recover refused:", refused is not None)
    assert not (rep["recoverable"] and refused is not None), (
        "inspect-only answered recoverable, recover refused: " + (refused or "")[:200])


def test_repair_schema_does_not_call_a_sound_store_at_another_version_damaged(v100_home):
    rep = V2StoreAdmin(v100_home / "state.db", read_only=False).repair_schema()
    print("repair_schema:", rep)
    assert "damaged" not in (rep.get("error") or ""), rep


# ------------------------------------------------------------------ F3, added

def test_inspect_only_reports_the_version_refusal_recover_raises(v100_home, tmp_path):
    rep = _recovery.recover(v100_home / "state.db", tmp_path / "unused" / "state.db", inspect_only=True)
    refused = _recover_refusal(v100_home / "state.db", tmp_path / "out")
    assert refused == _ddl.version_refusal("state.db", 100)
    assert rep["recoverable"] is False
    assert rep["errors"] == [refused]
    assert rep["source_unchanged"] is True and rep["operation"] == "inspect"


def test_a_current_version_source_is_unchanged(tmp_path):
    home = _home(tmp_path)
    rep = _recovery.recover(home / "state.db", tmp_path / "unused" / "state.db", inspect_only=True)
    assert rep["recoverable"] is True and rep["errors"] == []
    assert list(rep) == ["operation", "source", "tables", "errors", "recoverable", "source_unchanged"]
    assert _recover_refusal(home / "state.db", tmp_path / "out") is None


def test_a_source_holding_a_segment_value_is_not_recoverable(tmp_path):
    """The reviewer's second case: a current-version source whose ``store`` table carries a hand-added ``segment``
    column with a value. The recover refuses it (the alias check, before the stamp); inspect-only must agree."""
    home = _home(tmp_path)
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as c:
        c.execute("ALTER TABLE store ADD COLUMN segment TEXT")
        c.execute("UPDATE store SET segment = 'seg'")
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    rep = _recovery.recover(home / "state.db", tmp_path / "unused" / "state.db", inspect_only=True)
    refused = _recover_refusal(home / "state.db", tmp_path / "out")
    assert refused is not None and _recovery.alias_data_refusal({"store.segment": 1}) in refused
    assert rep["recoverable"] is False
    assert rep["errors"] == [refused]


def test_a_damaged_source_keeps_its_table_errors_only(tmp_path):
    """A source whose required tables do not read: the recover refuses on them first and never reaches the version
    check, so inspect-only adds nothing to its table errors."""
    home = _home(tmp_path)
    _wreck(home / "state.db")
    rep = _recovery.recover(home / "state.db", tmp_path / "unused" / "state.db", inspect_only=True)
    assert rep["recoverable"] is False
    assert rep["errors"] and all(not e.startswith("state.db ") for e in rep["errors"])


# ------------------------------------------------------------------ F4, added

def test_a_sound_store_at_another_version_gets_the_version_refusal(v100_home):
    rep = V2StoreAdmin(v100_home / "state.db", read_only=False).repair_schema()
    assert rep == {"repaired": False, "strategy": None, "backup_path": None,
                   "error": _ddl.version_refusal("state.db", 100)}
    assert "hermes sessions recover" not in rep["error"]
    # Nothing moved aside (the read-only stamp reads may leave -wal/-shm sidecars, as before the fix).
    assert all((v100_home / name).is_file() for name in FILES)
    assert not [p for p in v100_home.iterdir() if ".damaged-" in p.name]


def test_payloads_db_alone_at_another_version_gets_its_version_refusal(tmp_path):
    home = _home(tmp_path)
    _stamp(home, 100, ("payloads.db",))
    rep = V2StoreAdmin(home / "state.db", read_only=False).repair_schema()
    assert rep["repaired"] is False and rep["error"] == _ddl.version_refusal("payloads.db", 100)


def test_projections_db_alone_at_another_version_is_rebuilt_as_today(tmp_path):
    home = _home(tmp_path)
    _stamp(home, 100, ("projections.db",))
    rep = V2StoreAdmin(home / "state.db", read_only=False).repair_schema()
    assert rep["repaired"] is True and rep["strategy"] == "rebuild_projections" and rep["error"] is None
    assert Path(rep["backup_path"]).exists()
    StoreHolder(home / "state.db", read_only=True).close()      # recreated empty, at this version


@pytest.mark.parametrize("how", ["not_v2", "wrecked"])
def test_a_damaged_store_keeps_todays_message(tmp_path, how):
    home = _home(tmp_path)
    if how == "not_v2":
        with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as c:
            c.execute("PRAGMA application_id = 0")
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    else:
        _wreck(home / "state.db")
    rep = V2StoreAdmin(home / "state.db", read_only=False).repair_schema()
    assert rep == {"repaired": False, "strategy": None, "backup_path": None, "error": _DAMAGED.format("state.db")}


def test_a_store_at_another_version_that_is_also_damaged_gets_the_version_refusal(v100_home):
    """Its stamp is read from page one before damage is judged: the salvage the damaged message names refuses any
    source at another version, so the version refusal (whose way out is the Hermes that wrote the store) is the
    answer that leads somewhere."""
    _wreck(v100_home / "state.db")
    rep = V2StoreAdmin(v100_home / "state.db", read_only=False).repair_schema()
    assert rep["repaired"] is False and rep["error"] == _ddl.version_refusal("state.db", 100)


def test_the_inspect_only_run_after_a_failed_repair_answers_not_recoverable(v100_home, tmp_path):
    """``hermes sessions repair`` prints an inspect-only pointer after every failed repair (hermes_cli, outside this
    fence): with F3 fixed, the run it points to (``--source`` the store's state.db, no backup was made) answers not
    recoverable with the version refusal."""
    admin = V2StoreAdmin(v100_home / "state.db", read_only=False)
    report = admin.repair_schema()
    assert report["repaired"] is False and report["backup_path"] is None
    inspect = admin.recover_transcripts(v100_home / "state.db", tmp_path / "unused.db", inspect_only=True)
    assert inspect["recoverable"] is False
    assert inspect["errors"] == [_ddl.version_refusal("state.db", 100)]


def test_declarative_repair_of_a_record_at_another_version_gets_the_version_refusal(v100_home):
    rep = V2StoreAdmin(v100_home / "state.db", read_only=False).repair_declarative_schema()
    assert rep == {"repaired": False, "strategy": None, "backup_path": None,
                   "error": _ddl.version_refusal("state.db", 100)}
