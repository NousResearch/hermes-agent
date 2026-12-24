"""Adversarial store inputs at the tagged opener boundary."""

import os
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_open import KEY, execute, migration

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import HomeView, Reporter, StepContext
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes.api import Member
from hermes_upgrade.passes.executions_open import open_work
from hermes_upgrade.passes.executions_open_memory import _journal, _lock_error, inspect
from hermes_upgrade.passes.machine import Machine


@pytest.mark.parametrize("before,after", [("0.20.0", "0.20.1"), ("0.23.1", "0.23.2"), ("1.0.1", "1.0.2")])
@pytest.mark.parametrize(
    "user,managed,delete,unknown",
    [
        (None, b"database: {journal_mode: DELETE}", True, False),
        ("database: {journal_mode: DELETE}", b"database: {other: true}", True, False),
        ("database: {journal_mode: DELETE}", b"database: null", True, False),
        # Owner ruling L2-9: a reference outside the reader's nine names is not reproducible here,
        # even when the variable is set. The mode is unknown and the store keeps its current one.
        ("database: {journal_mode: '${ HERMES_JOURNAL_MODE }'}", None, False, True),
        (
            "database: {journal_mode: WAL}",
            b"database: {journal_mode: '${env:HERMES_JOURNAL_MODE}'}",
            False,
            True,
        ),
    ],
)
def test_effective_mode(before, after, user, managed, delete, unknown) -> None:
    del before
    home = Mock(spec=HomeView)
    home.exists.side_effect = lambda name: name == "config.yaml" and user is not None
    home.is_file.side_effect = home.exists.side_effect
    home.read_text.return_value = user
    home.read_bytes.return_value = (user or "").encode()
    machine = replace(
        Machine.current(),
        managed_file=lambda name: managed if name == "config.yaml" else None,
        hermes_env=lambda name: "DeLeTe" if name == "HERMES_JOURNAL_MODE" else None,
    )
    inspected = inspect(home, machine, target=after)
    assert (inspected.require_delete, inspected.journal_unknown) == (delete, unknown)
    assert not (unknown and inspected.enable_wal)
    ctx = Mock(spec=StepContext, target=after)
    home.store_exists.return_value = False
    with open_work(ctx, Member(home, KEY), False, machine) as (_, memory):
        assert (memory.require_delete, memory.journal_unknown) == (delete, unknown)
        assert not (unknown and memory.enable_wal)


@pytest.mark.parametrize("stored", ["wal", "delete"])
def test_unknown_configured_mode_keeps_the_stored_mode(tmp_path: Path, stored: str) -> None:
    """Owner ruling L2-9: with an unreproducible reference neither DELETE nor WAL is applied."""
    home = Mock(spec=HomeView)
    home.exists.side_effect = lambda name: name == "config.yaml"
    home.is_file.side_effect = home.exists.side_effect
    user = "database: {journal_mode: '${HERMES_JOURNAL_MODE}'}"
    home.read_text.return_value = user
    home.read_bytes.return_value = user.encode()
    opposite = {"wal": "delete", "delete": "wal"}[stored]
    machine = replace(
        Machine.current(),
        managed_file=lambda name: None,
        hermes_env=lambda name: opposite if name == "HERMES_JOURNAL_MODE" else None,
    )
    memory = inspect(home, machine, target="1.0.2")
    assert memory.journal_unknown
    with closing(sqlite3.connect(tmp_path / "store.db", autocommit=True)) as db:
        assert db.execute(f"PRAGMA journal_mode={stored}").fetchone() == (stored,)
        db.execute("CREATE TABLE t(x)")
        assert _journal(db, memory, machine) == stored
        assert db.execute("PRAGMA journal_mode").fetchone() == (stored,)


@pytest.mark.parametrize("target,typed", [("0.21.4", False), ("0.21.5", True), ("1.0.2", True)])
@pytest.mark.parametrize(
    "code,text,legacy",
    [
        (sqlite3.SQLITE_BUSY_SNAPSHOT, "driver did not say why", False),
        (sqlite3.SQLITE_ERROR, "database is locked", True),
    ],
)
def test_lock_classifier_boundary(target, typed, code, text, legacy) -> None:
    home = Mock(spec=HomeView)
    home.store_exists.return_value = False
    home.read_text.side_effect = FileNotFoundError
    machine = replace(Machine.current(), managed_file=lambda _: None, mount_type=lambda _: "ext4")
    with open_work(Mock(spec=StepContext, target=target), Member(home, KEY), False, machine) as (_, memory):
        exc = sqlite3.OperationalError(text)
        exc.sqlite_errorcode = code
        assert _lock_error(exc, typed=memory.typed_lock_errors) is (not legacy if typed else legacy)


def test_known_difference_retargeted_foreign_key_is_not_published(tmp_path: Path) -> None:
    (tmp_path / KEY).parent.mkdir()
    (tmp_path / KEY).touch()
    execute(tmp_path, "0.22.4", "0.22.5")
    path = tmp_path / KEY
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(
            "INSERT INTO executions(id,job_id,source,process_id,pid,status,claimed_at) "
            "VALUES ('old','job','source','process',1,'unknown','earlier')"
        )
        db.execute("CREATE TABLE child(ref REFERENCES executions(id))")
        db.execute("INSERT INTO child VALUES ('old')")
    before = path.read_bytes(), path.stat().st_mode, path.stat().st_ino
    installation = discover(tmp_path)
    with pytest.raises(MigrationRolledBackError, match=r"executions\.db: new foreign key violation"):
        run(
            installation,
            [migration("0.22.5", "0.22.6")],
            reporter=Mock(spec=Reporter),
            evidence=detect(installation),
        )
    assert (path.read_bytes(), path.stat().st_mode, path.stat().st_ino) == before


@pytest.mark.parametrize(
    "check,damaged",
    [
        ("", False),
        (' CHECK(status IN ("unknown","cancelled","missed"))', False),
        (' CHECK(status IN ("unknown"))', True),
        (" CHECK(status IN ('unknown' ))", True),
        (" CHECK(status IN ('unknown','missed'))", True),
    ],
)
@pytest.mark.parametrize("view", [False, True])
def test_noop_rebuild_keeps_file_identity(tmp_path: Path, check: str, damaged: bool, view: bool) -> None:
    (tmp_path / KEY).parent.mkdir()
    (tmp_path / KEY).touch()
    execute(tmp_path, "0.22.4", "0.22.5")
    path = tmp_path / KEY
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("PRAGMA writable_schema=ON")
        (ddl,) = db.execute("SELECT sql FROM sqlite_schema WHERE name='executions'").fetchone()
        original = "CHECK(status IN\n               ('claimed','running','completed','failed','unknown'))"
        assert original in ddl
        db.execute("UPDATE sqlite_schema SET sql=? WHERE name='executions'", (ddl.replace(original, check),))
        db.execute("PRAGMA writable_schema=RESET")
        db.execute("CREATE INDEX local_status ON executions(status)")
        if view:
            db.execute("CREATE VIEW local_view AS SELECT status FROM executions")
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    installation = discover(tmp_path)
    for _ in range(2):
        outcome = run(
            installation,
            [migration("0.22.5", "0.22.6")],
            reporter=Mock(spec=Reporter),
            evidence=detect(installation),
        )
        assert len(outcome.owed) == int(damaged)
        if damaged:
            assert outcome.owed[0].kind == "damaged" and "J19: cron/executions.db:" in outcome.owed[0].message
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("shadow", [False, True])
def test_quoted_status_rhs_resolves_against_declaration(tmp_path: Path, shadow: bool, monkeypatch) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    execute(tmp_path, "0.22.5", "0.22.6")
    connect = sqlite3.connect
    with closing(connect(path, autocommit=True)) as db:
        ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name='executions'").fetchone()[0]
        ddl = re.sub(
            r"CHECK\s*\(status IN\s*\([^)]*\)\)",
            """CHECK (status IN ('unknown',"missed","cancelled"))""",
            ddl,
        )
        if shadow:
            ddl = ddl.rstrip()[:-1] + ", MISSED TEXT DEFAULT 'x', cancelled TEXT DEFAULT 'y')"
        db.execute("DROP TABLE executions")
        db.execute(ddl)
        db.execute(
            "INSERT INTO executions(rowid,id,job_id,source,process_id,pid,status,claimed_at) "
            "VALUES(3,'a','job','cron','p',1,'unknown','past')"
        )
        db.execute("CREATE INDEX review_marker ON executions(status)")
        for value in ("missed", "cancelled"):
            db.execute("SAVEPOINT control")
            if shadow:
                with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                    db.execute("UPDATE executions SET status=?", (value,))
            else:
                db.execute("UPDATE executions SET status=?", (value,))
            db.execute("ROLLBACK TO control")
            db.execute("RELEASE control")

    trace = []

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(trace.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    install = discover(tmp_path)
    result = run(
        install, [migration("0.22.5", "0.22.6")], reporter=Mock(spec=Reporter), evidence=detect(install)
    )
    assert [(o.kind, o.message) for o in result.owed] == (
        [("unknown", f"{KEY}: could not verify whether the declaration admits missed and cancelled")]
        if shadow
        else []
    )
    # v0.22.6:cron/executions.py:117-133 copies named columns, not rowid, and drops the old index.
    with closing(connect(path)) as db:
        assert db.execute("SELECT rowid,status FROM executions").fetchall() == [
            (1 if shadow else 3, "unknown")
        ]
        assert db.execute("SELECT count(*) FROM sqlite_schema WHERE name='review_marker'").fetchone() == (
            0 if shadow else 1,
        )
    assert trace.count("ALTER TABLE executions RENAME TO executions_pre_widen") == int(shadow)


def test_accepting_alternate_check_with_pending_index_is_not_reported(tmp_path: Path) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    execute(tmp_path, "0.22.5", "0.22.6")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name='executions'").fetchone()[0]
        db.execute("DROP TABLE executions")
        db.execute(ddl.replace("'cancelled','missed'", '"cancelled","missed"'))
    assert execute(tmp_path, "0.22.5", "0.22.6") == [False]
    assert execute(tmp_path, "0.22.5", "0.22.6") == [True]


def test_known_difference_last_good_config_is_not_used_for_journal(tmp_path: Path) -> None:
    # v1.0.2:hermes_cli/config.py:1912-1927 restores the newest good file on cold parse failure.
    # Offline, even a usable WAL backup cannot change the existing DELETE mode.
    backup = tmp_path / "backups/config/config.yaml.good.20261212-120000"
    backup.parent.mkdir(parents=True)
    backup.write_text("database: {journal_mode: WAL}")
    (tmp_path / "config.yaml").write_text("database: [")
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    assert execute(tmp_path, "1.0.1", "1.0.2") == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)


@pytest.mark.parametrize(
    "before,after", [("0.20.0", "0.20.1"), ("0.22.5", "0.22.6"), ("1.0.0", "1.0.1"), ("1.0.1", "1.0.2")]
)
@pytest.mark.parametrize("shape", ["empty", "dangling", "literal-default"])
def test_tagged_cold_defaults_allow_wal(tmp_path, before, after, shape):
    # File stat follows symlinks. ENOENT bypasses the user read; empty parses as no overrides.
    # v2026.8.13:hermes_cli/config.py:3415-3419,3459-3464;
    # v0.22.6:hermes_cli/config.py:2115-2118,2248-2252;
    # v1.0.2:hermes_cli/config.py:1885-1888,2020-2024,2054-2056; sqlite_support.py:165-175.
    config = tmp_path / "config.yaml"
    if shape == "dangling":
        config.symlink_to("missing.yaml")
    else:
        config.write_text("" if shape == "empty" else "database: {journal_mode: SAMPLE}\n")
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    assert execute(tmp_path, before, after) == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert config.is_symlink() if shape == "dangling" else config.is_file()


@pytest.mark.parametrize("unknown", ["UNRESOLVED", "NOT_REPRODUCIBLE"])
def test_effective_config_unknown_marker_is_never_coerced(tmp_path, monkeypatch, unknown):
    from hermes_upgrade.lib import effective_config

    class Marker:
        def __bool__(self):
            raise AssertionError("must not coerce an unknown value to bool")

        def __str__(self):
            raise AssertionError("must not coerce an unknown value to str")

    marker = Marker()
    monkeypatch.setattr(effective_config, unknown, marker)
    monkeypatch.setattr(effective_config, "lookup", lambda *_: marker)
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    assert execute(tmp_path, "1.0.1", "1.0.2") == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)


def owed(root: Path, before: str, after: str) -> list[tuple[str, str]]:
    installation = discover(root)
    result = run(installation, [migration(before, after)], reporter=Mock(spec=Reporter),
                 evidence=detect(installation))
    return [(o.kind, o.message) for o in result.owed]


def refuses_write(path: Path) -> bool:
    # The tagged opener initializes the actual path (v1.0.2:hermes_cli/sqlite_util.py:42-66).
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute("CREATE TABLE probe(x)")
    except sqlite3.OperationalError:
        return True
    return False


def image(path: Path):
    st = path.stat()
    return path.read_bytes(), st.st_ino, st.st_mode, st.st_mtime_ns


LEDGER_REFUSED = ("damaged", f"executions-open: {KEY}: stored permissions prevent opening for write")


# J23 is retired (one rule for every store): no private-copy upgrade of a ledger the opener cannot write.
@pytest.mark.parametrize("before,after", [("0.20.0", "0.20.1"), ("0.23.1", "0.23.2"), ("1.0.1", "1.0.2")])
@pytest.mark.parametrize("mode", [0o400, 0o444])
def test_unwritable_main_is_left_untouched_and_reported_once(tmp_path: Path, mode, before, after) -> None:
    from hermes_upgrade.passes.executions_open import VARIANTS

    assert not any(d.id == "J23" for variant in VARIANTS for d in variant.deviations)
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE retained(id TEXT)")
    path.chmod(mode)
    if not refuses_write(path):
        pytest.skip("process can write a read-only file")
    original = image(path)
    for _ in range(2):  # Nothing was published, so a rerun reports the same ledger again.
        assert owed(tmp_path, before, after) == [LEDGER_REFUSED]
        assert image(path) == original
        assert sorted(p.name for p in path.parent.iterdir()) == ["executions.db"]


def test_unwritable_main_with_complete_declaration_is_not_reported(tmp_path: Path) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    assert owed(tmp_path, "1.0.1", "1.0.2") == []
    path.chmod(0o400)
    original = image(path)
    assert owed(tmp_path, "1.0.1", "1.0.2") == []
    assert image(path) == original


def test_unwritable_damaged_main_keeps_q07_report(tmp_path: Path) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.write_bytes(b"not a SQLite store")
    path.chmod(0o400)
    original = image(path)
    assert owed(tmp_path, "1.0.1", "1.0.2") == [
        ("damaged", f"executions-open: {KEY}: SQLite could not read the execution schema")
    ]
    assert image(path) == original


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root writes a read-only file")
def test_readonly_sidecars_are_left_untouched_and_reported_once(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    home = tmp_path / "home"
    path = home / KEY
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(source, autocommit=True)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE retained(id TEXT)")
        db.execute("INSERT INTO retained VALUES ('committed in WAL')")
        for suffix in ("", "-wal", "-shm"):
            copy = path.with_name(path.name + suffix)
            copy.write_bytes(source.with_name(source.name + suffix).read_bytes())
            if suffix:
                copy.chmod(0o400)
    before = {p.name: (p.read_bytes(), p.stat().st_mode, p.stat().st_ino) for p in path.parent.iterdir()}
    # SQLite cannot write the companions it uses: the tagged opener fails, the engine refuses the
    # store (StoreMemberReadOnlyError), and the pass reports it by path without staging anything.
    installation = discover(home)
    result = run(installation, [migration("0.23.1", "0.23.2")], reporter=Mock(spec=Reporter),
                 evidence=detect(installation))
    assert result.completed == 1
    assert len(result.owed) == 1 and KEY in result.owed[0].message
    assert {p.name: (p.read_bytes(), p.stat().st_mode, p.stat().st_ino)
            for p in path.parent.iterdir()} == before
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).chmod(0o600)
    assert execute(home, "0.23.1", "0.23.2") == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT id FROM retained").fetchall() == [("committed in WAL",)]
