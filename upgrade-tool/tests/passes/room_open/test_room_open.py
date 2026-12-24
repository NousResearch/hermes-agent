import errno
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from stat import S_IMODE
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import plan, registry, room_open
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_open import BINDING, VARIANTS


def gateway_witness(root):
    sessions = root / "sessions"
    sessions.mkdir(exist_ok=True)
    (sessions / "sessions.json").write_text(
        '{"k":{"session_key":"k","session_id":"s","created_at":"2026-01-01T00:00:00",'
        '"updated_at":"2026-01-01T00:00:00"}}', encoding="utf-8",
    )


def execute(root, target, machine=None, *, dashboard=False):
    if dashboard:
        gateway_witness(root)
        (root / "config.yaml").write_text("dashboard:\n  sessions: legacy\n", encoding="utf-8")
    previous = RELEASES[RELEASES.index(target) - 1]
    installation = discover(root)
    if machine is None:
        steps = tuple(step for step in registry.steps(target) if step.id == "room-open")
    else:
        steps = Registry(
            plan.PLANS, plan.PASSES, {"room-open": replace(BINDING, machine=machine)}, VARIANTS,
        ).steps(target)
    assert len(steps) == 1, "room-open is not registered at this target"
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(previous, target, steps)], reporter=reporter,
                 evidence=detect(installation))
    return reporter, result


def create(path, sql):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(sql)


def query(path, sql):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


@pytest.mark.parametrize("target", [t for t, passes in plan.PLANS.items() if "room-open" in passes])
def test_first_standalone_read_installs_schema(tmp_path, target):
    gateway_witness(tmp_path)
    (tmp_path / "config.yaml").write_text("dashboard:\n  sessions: legacy\n", encoding="utf-8")
    create(tmp_path / "state.db", """
      CREATE TABLE schema_version(version INTEGER);
      INSERT INTO schema_version VALUES (26);
      CREATE TABLE gateway_routing(note);
      INSERT INTO gateway_routing VALUES('keep');
    """)
    reporter, result = execute(tmp_path, target)
    assert not result.owed
    assert [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list] == [False]
    path = tmp_path / ("state.db" if target in ("0.21.0", "0.21.1") else "shared-state.db")
    assert query(path, "SELECT room_id, event_bytes FROM hosted_rooms") == []
    assert query(tmp_path / "state.db", "SELECT * FROM gateway_routing") == [("keep",)]
    before = path.read_bytes(), path.stat().st_mtime_ns
    reporter, result = execute(tmp_path, target)
    assert not result.owed
    assert [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list] == [True]
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)


def test_bad_legacy_child_rolls_back_copy_but_keeps_schema(tmp_path):
    create(tmp_path / "state.db", """
        CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
          created_at REAL, updated_at REAL);
        INSERT INTO hosted_rooms VALUES('a','source','[]',1,1);
        CREATE TABLE hosted_room_events(room_id TEXT, seq INT, event_id TEXT, kind TEXT,
          payload_json TEXT, created_at REAL);
        INSERT INTO hosted_room_events VALUES('missing-parent',1,'i','room.created','{}',1);
    """)
    _, result = execute(tmp_path, "0.21.4", dashboard=True)
    path = tmp_path / "shared-state.db"
    assert query(path, "SELECT room_id FROM hosted_rooms") == []
    assert query(path, "SELECT name FROM sqlite_master WHERE name='hosted_room_legacy_imports'") == []
    assert any("G11" in item.message for item in result.owed)


def test_import_keeps_destination_first_and_copies_children_not_leases(tmp_path):
    (tmp_path / "gateway_state.json").write_text("{}", encoding="utf-8")
    gateway_witness(tmp_path)
    execute(tmp_path, "0.21.3")
    path = tmp_path / "shared-state.db"
    create(path, """
        INSERT INTO hosted_rooms(room_id,name,members_json,authority_gateway_id,created_at,updated_at)
            VALUES('b','target','[]','legacy',0,0);
    """)
    create(tmp_path / "state.db", """
        CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
          created_at REAL, updated_at REAL);
        INSERT INTO hosted_rooms VALUES('a','source','[]',1,1),('b','wrong','[]',1,1);
        CREATE TABLE hosted_room_events(room_id TEXT, seq INT, event_id TEXT, kind TEXT,
          payload_json TEXT, created_at REAL);
        INSERT INTO hosted_room_events VALUES('a',1,'x','k','é',1),('b',1,'y','k','{}',1);
        CREATE TABLE hosted_room_driver_leases(room_id TEXT PRIMARY KEY);
        INSERT INTO hosted_room_driver_leases VALUES('a');
    """)
    execute(tmp_path, "0.21.4")
    actor = '{"id":"legacy","kind":"system"}'
    assert query(path, "SELECT room_id,name,event_bytes FROM hosted_rooms ORDER BY room_id") == [
        ("a", "source", len(("xk" + actor + "é").encode())), ("b", "target", 0),
    ]
    assert query(path, "SELECT room_id,actor_json FROM hosted_room_events") == [("a", actor)]
    assert query(path, "SELECT source,rooms FROM hosted_room_legacy_imports") == [("state.db", 1)]
    assert query(path, "SELECT name FROM sqlite_master WHERE name='hosted_room_driver_leases'") == []


@pytest.mark.parametrize("bad_source", ["directory", "corrupt", "orphan-wal"])
def test_only_truly_absent_source_gets_zero_receipt(tmp_path, bad_source):
    # A damaged state.db can itself withhold launch proof. Exercise import in an existing store.
    create(tmp_path / "shared-state.db", "CREATE TABLE unrelated(note)")
    source = tmp_path / "state.db"
    if bad_source == "directory":
        source.mkdir()
    elif bad_source == "corrupt":
        source.write_bytes(b"not a SQLite store")
    else:
        (tmp_path / "state.db-wal").write_bytes(b"unreadable family without the main file")
    _, result = execute(tmp_path, "0.21.4", dashboard=True)
    assert any("G11" in item.message for item in result.owed)
    path = tmp_path / "shared-state.db"
    assert query(path, "SELECT name FROM sqlite_master WHERE name='hosted_room_legacy_imports'") == []


def test_absent_source_gets_zero_receipt(tmp_path):
    _, result = execute(tmp_path, "0.21.4", dashboard=True)
    assert not result.owed
    assert query(tmp_path / "shared-state.db", "SELECT source,rooms FROM hosted_room_legacy_imports") == [
        ("state.db", 0),
    ]
    assert not (tmp_path / "state.db").exists()


def test_default_relay_leaves_absent_shared_store_absent(tmp_path):
    (tmp_path / "state.db").touch()
    (tmp_path / "gateway_state.json").write_text('{"desired_state":"running"}', encoding="utf-8")
    execute(tmp_path, "1.0.2")
    assert not (tmp_path / "shared-state.db").exists()
    assert query(tmp_path / "state.db", "SELECT name FROM sqlite_master WHERE name='hosted_rooms'") == []


def test_later_shared_member_does_not_veto_canonical_siblings(tmp_path):
    execute(tmp_path, "0.23.1", dashboard=True)
    shared = tmp_path / "shared-state.db"
    create(shared, "DROP INDEX idx_hosted_room_events_cursor;")
    (tmp_path / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    profile = tmp_path / "profiles" / "named"
    profile.mkdir(parents=True)
    create(profile / "state.db", "CREATE TABLE gateway_routing(note);")
    before = shared.read_bytes(), shared.stat().st_mtime_ns
    installation = discover(tmp_path)
    assert detect(installation).later_than("root", "shared-state.db", "0.22.1")
    _, result = execute(tmp_path, "0.22.1")
    assert not result.owed
    assert (shared.read_bytes(), shared.stat().st_mtime_ns) == before
    assert query(profile / "state.db", "SELECT room_id FROM hosted_rooms") == []


def test_forward_import_reads_uncheckpointed_legacy_wal(tmp_path):
    # Copy a cold image plus a committed WAL, not a live SQLite connection at the migration root.
    legacy = tmp_path / "legacy.db"
    root = tmp_path / "home"
    root.mkdir()
    create(legacy, """
      PRAGMA journal_mode=WAL;
      CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
                                created_at REAL, updated_at REAL);
    """)
    with closing(sqlite3.connect(legacy, autocommit=True)) as db:
        db.execute("INSERT INTO hosted_rooms VALUES('a','wal','[]',1,1)")
        shutil.copyfile(legacy, root / "state.db")
        shutil.copyfile(tmp_path / "legacy.db-wal", root / "state.db-wal")
    source = (root / "state.db", root / "state.db-wal")
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in source]
    _, result = execute(root, "0.21.4", dashboard=True)
    assert not result.owed
    assert query(root / "shared-state.db", "SELECT name FROM hosted_rooms") == [("wal",)]
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in source] == before
    assert not (root / "state.db-shm").exists()


@pytest.mark.parametrize(("target", "mount", "version", "setting", "mode"), [
    ("0.21.2", "virtiofs", (3, 54, 1), "", "wal"),
    ("0.21.3", "virtiofs", (3, 54, 1), "", "delete"),
    ("0.23.1", "nfs", (3, 54, 1), "", "wal"),
    ("0.23.2", "nfs", (3, 54, 1), "", "delete"),
    ("0.23.2", "nfs", (3, 54, 1), "wal", "wal"),
    ("0.23.2", "xfs", (3, 50, 4), "wal", "delete"),
    ("0.23.2", "xfs", (3, 50, 7), "wal", "wal"),
    ("0.23.2", "xfs", (3, 54, 1), "delete", "delete"),
])
def test_shared_journal_mode_uses_target_gates(tmp_path, target, mount, version, setting, mode):
    gateway_witness(tmp_path)
    (tmp_path / "config.yaml").write_text(
        f"dashboard:\n  sessions: legacy\ndatabase:\n  journal_mode: {setting or 'null'}\n", encoding="utf-8"
    )
    machine = replace(Machine.current(), sqlite_version=version, family="linux", mount_type=lambda _: mount)
    _, result = execute(tmp_path, target, machine)
    assert not result.owed
    assert query(tmp_path / "shared-state.db", "PRAGMA journal_mode") == [(mode,)]


def test_unreadable_raw_journal_setting_keeps_historical_network_default(tmp_path):
    (tmp_path / "shared-state.db").touch()
    (tmp_path / "config.yaml").write_text("database: [", encoding="utf-8")
    machine = replace(
        Machine.current(), sqlite_version=(3, 54, 1), family="linux", mount_type=lambda _: "nfs"
    )
    _, result = execute(tmp_path, "0.23.2", machine)
    assert not result.owed
    assert query(tmp_path / "shared-state.db", "PRAGMA journal_mode") == [("wal",)]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
@pytest.mark.parametrize("target", ["0.21.2", "0.21.4", "1.0.2"])
@pytest.mark.parametrize("umask", [0o022, 0o077])
def test_created_store_uses_umask_but_existing_store_keeps_mode(tmp_path, target, umask):
    gateway_witness(tmp_path)
    (tmp_path / "config.yaml").write_text("dashboard:\n  sessions: legacy\n", encoding="utf-8")
    machine = replace(Machine.current(), umask=umask)
    _, result = execute(tmp_path, target, machine)
    assert not result.owed
    db = tmp_path / "shared-state.db"
    assert S_IMODE(db.stat().st_mode) == 0o666 & ~umask
    db.chmod(0o640)
    create(db, "DROP INDEX idx_hosted_room_events_cursor;")
    _, result = execute(tmp_path, target, machine)
    assert not result.owed
    assert S_IMODE(db.stat().st_mode) == 0o640


def test_parked_profile_and_absent_holder_are_not_opened(tmp_path):
    (tmp_path / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    parked = tmp_path / "profiles" / "parked"
    parked.mkdir(parents=True)
    (parked / "gateway.parked").touch()
    db = parked / "state.db"
    create(db, "CREATE TABLE gateway_routing(note);")
    before = db.read_bytes(), db.stat().st_mtime_ns
    _, result = execute(tmp_path, "0.23.1")
    assert not result.owed
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before
    assert not (tmp_path / "state.db").exists()
    assert not (tmp_path / "shared-state.db").exists()


def test_journal_only_open_does_not_repeat_schema_or_receipt(tmp_path):
    gateway_witness(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("dashboard: {sessions: legacy}\ndatabase: {journal_mode: delete}\n", encoding="utf-8")
    execute(tmp_path, "0.23.2")
    db = tmp_path / "shared-state.db"
    receipt_sql = "SELECT * FROM hosted_room_legacy_imports"
    before = query(db, receipt_sql)
    assert query(db, "PRAGMA journal_mode") == [("delete",)]
    config.write_text("dashboard: {sessions: legacy}\ndatabase: {journal_mode: wal}\n", encoding="utf-8")
    _, result = execute(tmp_path, "0.23.2")
    assert not result.owed
    assert query(db, "PRAGMA journal_mode") == [("wal",)]
    assert query(db, receipt_sql) == before
    config.write_text("dashboard: {sessions: legacy}\ndatabase: {journal_mode: delete}\n", encoding="utf-8")
    reporter, result = execute(tmp_path, "0.23.2")
    assert not result.owed
    assert [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list] == [True]
    assert query(db, "PRAGMA journal_mode") == [("wal",)]


def test_rollback_destroyed_import_savepoint_stops_only_shared_member(tmp_path):
    execute(tmp_path, "0.21.3", dashboard=True)
    shared = tmp_path / "shared-state.db"
    create(shared, """
      CREATE TRIGGER trg_hosted_room_work_records_cancel_copy BEFORE INSERT ON hosted_rooms BEGIN
        SELECT RAISE(ROLLBACK, 'cancel the outer transaction');
      END;
    """)
    create(tmp_path / "state.db", """
      CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
                                created_at REAL, updated_at REAL);
      INSERT INTO hosted_rooms VALUES('a','source','[]',1,1);
    """)
    (tmp_path / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    profile = tmp_path / "profiles/named"
    profile.mkdir(parents=True)
    create(profile / "state.db", "CREATE TABLE gateway_routing(note)")
    before = shared.read_bytes()
    _, result = execute(tmp_path, "0.22.1")
    assert any("G11" in item.message and "restore" in item.message for item in result.owed)
    assert shared.read_bytes() == before
    assert query(profile / "state.db", "SELECT room_id FROM hosted_rooms") == []


def test_shared_and_profile_open_with_their_own_active_config(tmp_path):
    gateway_witness(tmp_path)
    root_cfg = tmp_path / "config.yaml"
    root_cfg.write_text(
        "multiplex_profiles: true\ndashboard: {sessions: legacy}\ndatabase: {journal_mode: delete}\n",
        encoding="utf-8",
    )
    profile = tmp_path / "profiles/named"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("database: {journal_mode: wal}\n", encoding="utf-8")
    create(profile / "state.db", "CREATE TABLE gateway_routing(note)")
    _, result = execute(tmp_path, "0.22.1")
    assert not result.owed
    assert query(tmp_path / "shared-state.db", "PRAGMA journal_mode") == [("delete",)]
    assert query(profile / "state.db", "PRAGMA journal_mode") == [("wal",)]


def test_a_ready_shared_read_only_path_does_not_change_journal(tmp_path):
    gateway_witness(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("dashboard: {sessions: legacy}\ndatabase: {journal_mode: delete}\n", encoding="utf-8")
    execute(tmp_path, "0.22.1")
    config.unlink()
    db = tmp_path / "shared-state.db"
    before = db.read_bytes(), db.stat().st_mtime_ns
    reporter, result = execute(tmp_path, "0.22.1")
    assert not result.owed
    assert [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list] == [True]
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before


def test_failed_write_opener_does_not_stop_canonical_sibling(tmp_path, monkeypatch):
    gateway_witness(tmp_path)
    shared = tmp_path / "shared-state.db"
    create(shared, "CREATE TABLE hosted_room_gateway_handoffs(room_id TEXT PRIMARY KEY, handed_at REAL)")
    (tmp_path / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    profile = tmp_path / "profiles/named"
    profile.mkdir(parents=True)
    create(profile / "state.db", "CREATE TABLE gateway_routing(note)")
    before = shared.read_bytes()
    actual = room_open.apply_journal

    def reject_shared(conn, machine, action):
        path = conn.execute("PRAGMA database_list").fetchone()[2]
        if "shared-state.db" in path:
            raise sqlite3.OperationalError("injected journal failure")
        actual(conn, machine, action)

    monkeypatch.setattr(room_open, "apply_journal", reject_shared)
    _, result = execute(tmp_path, "0.22.1")
    assert any("room-open" in item.message for item in result.owed)
    assert shared.read_bytes() == before
    assert query(profile / "state.db", "SELECT room_id FROM hosted_rooms") == []


# v0.23.0:tui_gateway/hosted_room_router_call.py:85-87,105-110 (DDL only).
CLAIMS_SQL = """CREATE TABLE IF NOT EXISTS hosted_room_router_claims (
    room_id TEXT NOT NULL, discussion_event_id TEXT NOT NULL, owner TEXT NOT NULL, expires_at REAL NOT NULL,
    PRIMARY KEY(room_id, discussion_event_id))"""


def physical(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, S_IMODE(info.st_mode), info.st_mtime_ns


@pytest.mark.parametrize("target", ["0.23.0", "0.23.4", "1.0.2"])
def test_router_claims_declaration_and_inode_stability(tmp_path, target):
    db = tmp_path / "shared-state.db"
    create(db, "CREATE TABLE unrelated(note)")
    oracle = tmp_path / "oracle.db"
    create(oracle, CLAIMS_SQL)
    _, result = execute(tmp_path, target)
    assert not result.owed
    schema = (
        "SELECT type,name,sql FROM sqlite_master WHERE tbl_name='hosted_room_router_claims' ORDER BY name"
    )
    assert query(db, schema) == query(oracle, schema)
    assert query(db, "SELECT * FROM hosted_room_router_claims") == []
    # The next opener cannot take over or expire a previous owner's row.
    create(db, "INSERT INTO hosted_room_router_claims VALUES ('r','e','old-owner',0)")
    before = physical(db)
    reporter, result = execute(tmp_path, target)
    assert not result.owed
    assert reporter.step_finished.call_args.kwargs["skipped"]
    assert physical(db) == before
    assert query(db, "SELECT * FROM hosted_room_router_claims") == [("r", "e", "old-owner", 0)]


@pytest.mark.parametrize("witness", ["marker", "empty-routing", "routing", "ledger", "mirror", "broken"])
def test_only_gateway_surface_establishes_launch(tmp_path, witness):
    path = tmp_path / "state.db"
    create(path, "CREATE TABLE gateway_routing(session_key TEXT PRIMARY KEY, entry_json TEXT)")
    (tmp_path / "gateway_state.json").write_text('{"desired_state":"running"}', encoding="utf-8")
    if witness == "routing":
        create(path, "INSERT INTO gateway_routing VALUES ('agent:main:test:chat:1','{}')")
    if witness == "ledger":
        # The tagged declaration (v2026.8.31:gateway/delivery_ledger.py:113-128): a table merely
        # named delivery_obligations is not ledger evidence (gateway.md:299, launch LM2).
        create(path, """CREATE TABLE delivery_obligations(obligation_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL, platform TEXT NOT NULL, chat_id TEXT NOT NULL, thread_id TEXT,
            content TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL, owner_pid INTEGER,
            owner_started_at INTEGER, last_error TEXT, adapter_profile TEXT)""")
    if witness in {"mirror", "broken"}:
        (tmp_path / "sessions").mkdir()
        mirror = ('{"k":{"session_key":"k","session_id":"s","created_at":"2026-01-01T00:00:00",'
                  '"updated_at":"2026-01-01T00:00:00"}}' if witness == "mirror" else "[")
        (tmp_path / "sessions/sessions.json").write_text(mirror, encoding="utf-8")
    before = physical(path)
    _, result = execute(tmp_path, "0.21.0")
    assert not result.owed
    # gateway.md:299 (round 15): routing rows never count alone; the ledger counts only before 0.21.1.
    if witness in {"ledger", "mirror"}:
        assert query(path, "SELECT room_id FROM hosted_rooms") == []
    else:
        assert physical(path) == before


def test_router_claims_do_not_create_absent_placement(tmp_path):
    _, result = execute(tmp_path, "0.23.0")
    assert not result.owed
    assert not (tmp_path / "shared-state.db").exists()
    assert not (tmp_path / "state.db").exists()


@pytest.mark.parametrize("target", ["0.23.0", "0.23.3", "1.0.2"])
def test_router_claims_sqlite_failure_publishes_committed_prefix(tmp_path, target):
    shared = tmp_path / "shared-state.db"
    create(shared, "CREATE TABLE unrelated(note)")
    # Use the same healthy authority baseline on both sides; remove one declaration and receipt.
    _, baseline = execute(tmp_path, "0.22.7" if target == "0.23.0" else "0.23.1", dashboard=True)
    assert not baseline.owed
    create(shared, """
        DROP INDEX idx_hosted_room_events_kind;
        DROP TABLE hosted_room_legacy_imports;
        DROP TABLE IF EXISTS hosted_room_router_claims;
        CREATE INDEX hosted_room_router_claims ON unrelated(note);
    """)
    query(shared, "PRAGMA journal_mode=DELETE")
    oracle = tmp_path / "oracle.db"
    shutil.copyfile(shared, oracle)
    # v0.23.0:gateway/hosted_rooms.py:383-395,445-458; v1.0.2:_hosted_rooms_schema.py:220-232,256-264.
    # Only the kind index and zero receipt are pending in the authority transaction.
    # v0.23.0:gateway/hosted_rooms_legacy_import.py:33-47,120-130; final storage variant:44-59,136-147.
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_hosted_room_events_kind ON hosted_room_events(room_id, kind, seq)"
        )
        db.execute("""CREATE TABLE IF NOT EXISTS hosted_room_legacy_imports (
            source TEXT PRIMARY KEY, imported_at REAL NOT NULL, rooms INTEGER NOT NULL
        )""")
        db.execute("INSERT INTO hosted_room_legacy_imports VALUES('state.db', 0, 0)")
        db.execute("COMMIT")
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        if target != "0.23.0":
            db.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="already an index named"):
            db.execute(CLAIMS_SQL)
        if db.in_transaction:
            db.execute("ROLLBACK")
    (tmp_path / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    profile = tmp_path / "profiles/named"
    profile.mkdir(parents=True)
    create(profile / "state.db", "CREATE TABLE delivery_obligations(id INTEGER)")
    _, result = execute(tmp_path, target)
    assert len(result.owed) == 1
    message = result.owed[0].message
    assert all(text in message for text in ("G24", "shared-state.db", "hosted_room_router_claims"))
    assert query(shared, "PRAGMA journal_mode") == query(oracle, "PRAGMA journal_mode")
    def schema(path):
        rows = query(path, "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name")
        return [(kind, name, table, "".join((ddl or "").split())) for kind, name, table, ddl in rows]

    assert schema(shared) == schema(oracle)
    assert query(shared, "SELECT * FROM hosted_rooms") == query(oracle, "SELECT * FROM hosted_rooms")
    assert query(shared, "SELECT source,rooms FROM hosted_room_legacy_imports") == query(
        oracle, "SELECT source,rooms FROM hosted_room_legacy_imports"
    )
    assert query(profile / "state.db", "SELECT * FROM hosted_room_router_claims") == []


def test_router_claims_staging_failure_is_fatal_with_cause(tmp_path, monkeypatch):
    path = tmp_path / "shared-state.db"
    create(path, "CREATE TABLE unrelated(note)")
    before = physical(path)
    failure = OSError("staging medium failed")

    def fail(_home, _key):
        raise failure

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="staging medium failed") as caught:
        execute(tmp_path, "0.23.0")
    assert caught.value.__cause__ is failure
    assert physical(path) == before


@pytest.mark.parametrize("version", [1, 9999])
def test_unsupported_physical_file_blocks_component(tmp_path, version):
    db = tmp_path / "state.db"
    create(db, "CREATE TABLE schema_version(version INTEGER);"
           f"INSERT INTO schema_version VALUES ({version});")
    before = db.read_bytes(), db.stat().st_mtime_ns
    (tmp_path / "gateway_state.json").write_text('{"desired_state":"running"}', encoding="utf-8")
    evidence = detect(discover(tmp_path))
    assert ("root", "state.db") in (*evidence.below_floor, *evidence.too_new)
    reporter, result = execute(tmp_path, "0.23.1")
    assert not result.owed
    assert [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list] == [True]
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before


@pytest.mark.parametrize("root_config", ["", "multiplex_profiles: false\n"])
def test_undecided_multiplex_does_not_open_named_placement(tmp_path, root_config):
    (tmp_path / "config.yaml").write_text(root_config, encoding="utf-8")
    profile = tmp_path / "profiles/named"
    profile.mkdir(parents=True)
    db = profile / "state.db"
    create(db, "CREATE TABLE gateway_routing(note)")
    before = db.read_bytes(), db.stat().st_mtime_ns
    execute(tmp_path, "0.23.1")
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before


@pytest.mark.parametrize("marker", ["profiles/.deleted/named", "profiles_run_elsewhere/named.json"])
def test_explicit_multiplex_leaves_excluded_profile_unchanged(tmp_path, marker):
    (tmp_path / "config.yaml").write_text("gateway: {multiplex_profiles: true}\n", encoding="utf-8")
    profile = tmp_path / "profiles/named"
    profile.mkdir(parents=True)
    marker_path = tmp_path / marker
    marker_path.parent.mkdir(exist_ok=True)
    marker_path.touch()
    db = profile / "state.db"
    create(db, "CREATE TABLE gateway_routing(note)")
    before = db.read_bytes(), db.stat().st_mtime_ns
    execute(tmp_path, "0.23.4")
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before

# v1.0.2:gateway/config.py:864-873,897-901,948; hermes_cli/gateway_multiplex_mode.py:264-269.
# RR-02: v1.0.2:gateway/config_loader.py:27-39 reads a malformed legacy file as {} under valid YAML.
@pytest.mark.parametrize(
    "case", ["named", "blocked-root", "unknown-legacy", "malformed-legacy", "unreadable-legacy"]
)
def test_root_served_placements(tmp_path, case):
    gateway_witness(tmp_path)
    named = tmp_path / "profiles/lab"
    named.mkdir(parents=True)
    (named / "config.yaml").write_bytes(b"{}")
    legacy = tmp_path / "gateway.json"
    if case == "unknown-legacy":
        legacy.mkdir()
    elif case in ("malformed-legacy", "unreadable-legacy"):
        legacy.write_bytes(b"{")
        (tmp_path / "config.yaml").write_bytes(b"multiplex_profiles: true\n")
        if case == "unreadable-legacy":
            if os.name == "nt":
                pytest.skip("stored POSIX modes")  # chmod(0) leaves it readable there
            legacy.chmod(0)
    else:
        legacy.write_bytes(b'{"multiplex_profiles":true}')
    if case == "blocked-root":
        # v1.0.2:gateway/run_bootstrap.py:693-705,959: the entire root launch is vetoed.
        (tmp_path / "profiles_run_elsewhere").mkdir()
        (tmp_path / "profiles_run_elsewhere/default.json").write_bytes(b"{}")
        (tmp_path / "config.yaml").write_bytes(b"multiplex_profiles: true")
    shared = tmp_path / "shared-state.db"
    root_db, named_db = tmp_path / "state.db", named / "state.db"
    for path in (root_db, named_db, shared):
        create(path, "CREATE TABLE harmless(value)")
    try:
        _, result = execute(tmp_path, "1.0.2")
    finally:
        if case == "unreadable-legacy":
            legacy.chmod(0o600)
    assert not result.owed
    check = "SELECT name FROM sqlite_schema WHERE name='hosted_rooms'"
    assert bool(query(root_db, check)) == (case != "blocked-root")
    assert bool(query(named_db, check)) == (case in ("named", "malformed-legacy"))
    assert query(shared, "SELECT * FROM hosted_room_router_claims") == []

# v1.0.2:gateway/run_runtime_listener.py:52-88: invalid private port vetoes boot.
def test_managed_listener_veto(tmp_path):
    gateway_witness(tmp_path)
    path = tmp_path / "state.db"
    create(path, "CREATE TABLE harmless(value)")
    before = physical(path)
    machine = replace(Machine.current(), managed_file=lambda key: b"gateway: {api_port: 70000}")
    execute(tmp_path, "1.0.2", machine)
    assert physical(path) == before


def test_store_header_nobody_can_read_is_left_alone(tmp_path, monkeypatch):
    """The header is asked only for a journal change; a failed look is one report and no change."""
    gateway_witness(tmp_path)
    (tmp_path / "config.yaml").write_text("dashboard:\n  sessions: legacy\n", encoding="utf-8")
    for name in ("state.db", "shared-state.db"):
        create(tmp_path / name, "CREATE TABLE retained(n);")
    path = tmp_path / "shared-state.db"
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    original, hits = View.read_prefix, []

    def fail(view, rel, size):
        if rel == path.name:
            hits.append(rel)
            raise OSError(errno.EIO, "injected")
        return original(view, rel, size)

    monkeypatch.setattr(View, "read_prefix", fail)
    monkeypatch.setattr(room_open, "journal_action", lambda *args, **kwargs: "wal")
    _, result = execute(tmp_path, "1.0.2")
    assert hits == [path.name]
    assert [o.message for o in result.owed] == ["room-open: Cannot read hosted-room placement schema."]
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
