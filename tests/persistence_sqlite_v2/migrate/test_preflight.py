"""P0 refusals of ``migrate-store``: each refuses with its reason before the
migration writes anything (no work area, no backup) and leaves the config and the store as they were."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from collections import namedtuple
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence.sqlite_v2 import _ddl
from persistence.sqlite_v2.migrate import MigrationRefused, _engine, _preflight, _stage
from persistence.sqlite_v2.migrate._layout import Layout
from sqlite_support import WalUnsupportedError
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("preflight") / "template" / "home")


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def _untouched(home: Path, before: str) -> None:
    layout = Layout(home)
    assert not layout.work.exists() and layout.backups() == []
    assert kw.provider(home) == "sqlite"
    assert kw.canonical(home / "state.db") == before


def _migrate(home: Path):
    from hermes_cli.sessions_migrate_store import reserve

    return _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name), reserve=reserve, chunk=3)


def test_refuses_while_a_holder_has_the_store_open(home):
    """A second process holding state.db makes the command exit 1 with the holder refusal text."""
    before = kw.canonical(home / "state.db")
    holder = subprocess.Popen([sys.executable, "-c", (
        "import sqlite3, sys, time\n"
        "c = sqlite3.connect(sys.argv[1]); c.execute('SELECT COUNT(*) FROM sessions').fetchall()\n"
        "print('ready', flush=True); time.sleep(120)\n"), str(home / "state.db")],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ready"
        done = kw.run(home, {})
    finally:
        holder.kill()
        holder.wait()
    assert done.returncode == 1, done.stdout + done.stderr
    assert "(held)" in done.stdout and "another process is using" in done.stdout
    _untouched(home, before)


def test_refuses_unless_provider_is_legacy(home):
    """Config sqlite-v2 gives wrong_provider."""
    kw.write_config(home, "sqlite-v2")
    before = kw.canonical(home / "state.db")
    with pytest.raises(MigrationRefused) as exc:
        _migrate(home)
    assert exc.value.reason == "wrong_provider"
    assert not Layout(home).work.exists() and Layout(home).backups() == []
    assert kw.provider(home) == "sqlite-v2" and kw.canonical(home / "state.db") == before


def test_refuses_without_a_store_or_with_a_foreign_one(tmp_path, home):
    empty = tmp_path / "empty" / "home"
    empty.mkdir(parents=True)
    with pytest.raises(MigrationRefused) as exc:
        _migrate(empty)
    assert exc.value.reason == "no_store" and not (empty / "state.db").exists()
    foreign = tmp_path / "foreign" / "home"
    foreign.mkdir(parents=True)
    with closing(sqlite3.connect(str(foreign / "state.db"))) as conn:
        conn.execute("CREATE TABLE t(x)")
    with pytest.raises(MigrationRefused) as exc:
        _migrate(foreign)
    assert exc.value.reason == "not_legacy"


def test_refuses_a_store_already_migrated(template, tmp_path):
    switched = kw.copy_home(template, tmp_path / "s" / "home")
    kw.make_switched(switched)
    kw.write_config(switched, "sqlite")  # even under config sqlite, never migrate a sqlite-v2 file
    (switched / "state.db.v2-migration" / "MIGRATION.json").unlink()
    with pytest.raises(MigrationRefused) as exc:
        _migrate(switched)
    assert exc.value.reason == "not_legacy"


def test_refuses_without_disk_headroom(home, monkeypatch):
    """Free space below 1.55 x the source refuses before P1."""
    size = (home / "state.db").stat().st_size
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(_preflight.shutil, "disk_usage", lambda _p: usage(10 * size, 9 * size, int(1.5 * size)))
    before = kw.canonical(home / "state.db")
    with pytest.raises(MigrationRefused) as exc:
        _migrate(home)
    assert exc.value.reason == "disk" and "1.55" in exc.value.detail
    _untouched(home, before)


def test_refuses_where_a_sqlite_v2_store_cannot_run(home, monkeypatch):
    """Step 1's check refuses the new files where WAL is off or unsafe: asked first, before the backup is made."""
    asked = []

    def refuse(path):
        asked.append(Path(path).parent)
        raise WalUnsupportedError("database.journal_mode is delete in config.yaml")

    monkeypatch.setattr(_ddl, "refuse_unsafe_wal", refuse, raising=False)
    before = kw.canonical(home / "state.db")
    with pytest.raises(MigrationRefused) as exc:
        _migrate(home)
    assert exc.value.reason == "wal" and "journal_mode is delete" in exc.value.detail and asked == [home]
    _untouched(home, before)


def test_refuses_families_no_step_carries(home, monkeypatch):
    monkeypatch.setattr(_stage, "unsupported", lambda _source: ["telegram_topics"])
    before = kw.canonical(home / "state.db")
    with pytest.raises(MigrationRefused) as exc:
        _migrate(home)
    assert exc.value.reason == "unsupported" and "telegram_topics" in exc.value.detail
    _untouched(home, before)


def test_refuses_when_the_profile_is_reserved(home):
    """A gateway (or another maintenance run) owning the profile refuses the run with reason held."""
    before = kw.canonical(home / "state.db")
    script = ("import sys, time\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[2])\n"
              "from gateway.runtime_ownership import exclusive_maintenance\n"
              "with exclusive_maintenance([Path(sys.argv[1])], purpose='test'):\n"
              "    print('ready', flush=True); time.sleep(120)\n")
    other = subprocess.Popen([sys.executable, "-c", script, str(home), str(kw.REPO)], stdout=subprocess.PIPE,
                             text=True, env={**os.environ, "HERMES_HOME": str(home)})
    try:
        assert other.stdout.readline().strip() == "ready"
        with pytest.raises(MigrationRefused) as exc:
            _migrate(home)
    finally:
        other.kill()
        other.wait()
    assert exc.value.reason == "held"
    _untouched(home, before)


def test_the_preflight_probes_only_read_the_store(home):
    """Every P0 probe of the live store reads it on a ``mode=ro`` ``query_only`` connection: identity and bytes
    unchanged, and a write on that connection is refused."""
    state_db = home / "state.db"
    before, digest = _preflight.identity(state_db), kw.sha(state_db)
    assert _preflight.legacy_store(state_db) == SCHEMA_VERSION
    assert _preflight.drift(state_db, home) is None
    assert _stage.unsupported(state_db) == [] and not _preflight.is_v2(state_db)
    _preflight.require_quiet_wal(state_db)
    with closing(_preflight.connect_ro(state_db)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE probe_write(x)")
    assert _preflight.identity(state_db) == before and kw.sha(state_db) == digest


def test_a_wal_holding_frames_is_refused_without_a_checkpoint(home):
    """Frames in the live WAL are refused (reason held): the migration never checkpoints the store it reads."""
    wal = Path(f"{home / 'state.db'}-wal")
    wal.write_bytes(b"\x37\x7f\x06\x82" + b"\x00" * 60)
    with pytest.raises(MigrationRefused) as exc:
        _preflight.require_quiet_wal(home / "state.db")
    assert exc.value.reason == "held" and wal.stat().st_size == 64


def test_a_young_v2_store_whose_stamp_is_only_in_its_wal_reads_as_v2(tmp_path):
    import persistence_assembly
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession

    home = tmp_path / "young"
    home.mkdir()
    (home / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as handle:
        handle.sessions.create(NewSession(session_id=SessionId("s"), source="cli"))
        assert _preflight.is_v2(home / "state.db")
        _preflight.v2_store(home)
        assert _preflight.v2_row_counts(home / "state.db") == {"sessions": 1, "messages": 0}
    assert _preflight.is_v2(home / "state.db")
    assert not _preflight.is_v2(tmp_path / "missing.db")


def _set_schema_version(home: Path, version: int) -> None:
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("DELETE FROM schema_version")
        conn.execute("INSERT INTO schema_version (version) VALUES (?)", (version,))
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def test_a_store_from_a_newer_hermes_is_refused(home):
    _set_schema_version(home, SCHEMA_VERSION + 1)
    before = kw.canonical(home / "state.db")
    with pytest.raises(MigrationRefused) as exc:
        _migrate(home)
    assert exc.value.reason == "schema"
    _untouched(home, before)


def test_an_older_store_migrates_from_its_normalised_private_copy(home):
    """A store at an older legacy schema is brought up to date on the migration's private copy of the backup (main's
    open-time upkeep), never in place: the live file keeps its bytes until the switch links it aside."""
    _set_schema_version(home, SCHEMA_VERSION - 2)
    digest = kw.sha(home / "state.db")
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    led = kw.read_json(Layout(home).migration_json)
    assert led["normalised"] == f"schema version {SCHEMA_VERSION - 2}"
    assert kw.read_json(Layout(home).checks_json)["all_pass"] is True
    [backup] = Layout(home).backups()
    assert kw.sha(backup / "state.db") == digest and kw.provider(home) == "sqlite-v2"


def test_a_session_whose_parent_is_gone_migrates_and_is_listed(home):
    """Main hides such a session, although it lists one whose parent it deleted itself. The link is cleared on the
    private copy, so the session is listed after the migration, a delegate's stays hidden, and the backup keeps its
    bytes."""
    gone = (("plain", "{}"), ("branch", '{"_branched_from": "gone"}'), ("worker", '{"_delegate_from": "gone"}'))
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        for at, (sid, config) in enumerate(gone):
            conn.execute("INSERT INTO sessions(id, source, started_at, parent_session_id, model_config)"
                         " VALUES (?, 'cli', ?, 'gone', ?)", (f"gone-{sid}", 1_795_000_000.0 + at, config))
            conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                         (f"gone-{sid}", f"{sid} question", 1_795_000_000.0 + at))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    listed = ("import persistence_assembly as pa\n"
              "from persistence.conversation.sessions import SessionQuery, SessionWindow\n"
              "with pa.open_persistence(pa.profile_scope(), eager=True) as store:\n"
              "    print(sorted(str(e.session.session_id) for e in store.sessions.list_sessions(\n"
              "        SessionQuery(), SessionWindow(limit=200)) if str(e.session.session_id).startswith('gone-')))\n")

    def shown() -> str:
        return subprocess.run([sys.executable, "-c", listed], cwd=str(kw.REPO), capture_output=True, text=True, check=True,
                              env={**os.environ, "HERMES_HOME": str(home)}).stdout.strip()

    assert shown() == "['gone-branch']"
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    digest = kw.sha(home / "state.db")
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    assert kw.read_json(Layout(home).migration_json)["normalised"] == "a session's parent is gone"
    assert shown() == "['gone-branch', 'gone-plain']"
    [backup] = Layout(home).backups()
    assert kw.sha(backup / "state.db") == digest
