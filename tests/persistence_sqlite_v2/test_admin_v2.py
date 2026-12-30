"""The sqlite-v2 physical admin doors: ``V2StoreAdmin`` over the three files and ``V2ProfileRepairAdmin`` on the
canonical schema.

Stores are created by the provider's own writable open and seeded with raw rows through the canonical DDL; every
verb is then driven through the admin handle the backend's doors return. G1: the profile-repair finders and fixers
run a fixed number of statements however many sessions or ids they touch. G2: every statement the admin package
declares is planned by ``test_query_plans.py``; here the audit (``conftest``) holds each verb run to registered SQL,
and a census proves the admin modules declare their statements.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import PermanentStoreError, SessionLedgered, StoreContention
from persistence.core.admin import PHYSICAL_ADMIN, HealthCheckUnavailable, ProfileRepairAdmin, StoreAdmin
from persistence.sqlite_v2 import _backend, _holder, _registry, sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2ProfileRepairAdmin, V2StoreAdmin, _holders
from tests.contracts._waiting import wait_past
from tests.persistence_sqlite_v2.conftest import require_implemented
from tests.persistence_sqlite_v2 import statement_counting
from tests.waiting import wait_until

FILES = ("state.db", "payloads.db", "projections.db")
# The body key of the seeded prompt text 'p' (the sha256 of the text).
_P_SHA = "148de9c5a7a44d19e56cd9ae1a554bf67847afb0c58f6e12fa29ac7ddfca9940"


# ------------------------------------------------------------------ stores and seeds

def _store(directory: Path) -> Path:
    """A fresh, quiet sqlite-v2 store at ``directory`` (created by the provider's writable open)."""
    directory.mkdir(parents=True, exist_ok=True)
    StoreHolder(directory / "state.db").close()
    return directory / "state.db"


def _wreck(path: Path) -> None:
    """Checkpoint ``path``'s WAL into it, then overwrite every page after page one (the header stays readable)."""
    _raw(path, "PRAGMA wal_checkpoint(TRUNCATE)")
    with open(path, "r+b") as handle:
        handle.seek(4096)
        handle.write(b"\xff" * (path.stat().st_size - 4096))


def _raw(db: Path, sql: str, params: Any = ()) -> list[tuple]:
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        return conn.execute(sql, params).fetchall()


def _seed(db: Path, sid: str, *, key: str | None = None, profile: str | None = None, source: str = "telegram",
          chat_id: str | None = None, messages: int = 2, title: str | None = None, blob: bytes | None = None,
          parent: str | None = None, ledger: bool = False) -> None:
    """One session with its origin, ``messages`` user/assistant entries with text parts, a prefix entry, a usage
    row, and (``blob``) a spilled body in payloads.db named by a part."""
    now = time.time()
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("ATTACH DATABASE ? AS pl", (str(db.with_name("payloads.db")),))
        conn.execute("BEGIN")
        conn.execute("INSERT OR IGNORE INTO principals (id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT INTO sessions (id, owner_principal_id, created_via, created_at, title, title_source) "
                     "VALUES (?, 'uid:1', ?, ?, ?, ?)", (sid, source, now, title, "user" if title else None))
        conn.execute("INSERT INTO session_origins (session_id, source, session_key, chat_id, profile_name, "
                     "origin_text, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (sid, source, key, chat_id, profile, json.dumps({"profile": profile or "default"}), now))
        conn.execute("INSERT INTO session_views (principal_id, session_id, pinned, updated_at) "
                     "VALUES ('uid:1', ?, 1, ?)", (sid, now))
        if parent is not None:
            conn.execute("INSERT INTO links (session_id, kind, from_session_id, created_at) "
                         "VALUES (?, 'continuation', ?, ?)", (sid, parent, now))
        sha = f"{abs(hash(sid)) % (1 << 60):064x}"
        conn.execute("INSERT OR IGNORE INTO prefix_prompts (sha256, system_prompt) VALUES (?, 'p')", (_P_SHA,))
        conn.execute("INSERT OR IGNORE INTO prefixes (sha256, system_prompt_sha256, created_at) VALUES (?, ?, ?)",
                     (sha, _P_SHA, now))
        conn.execute("INSERT INTO messages (session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "VALUES (?, 1, 'prefix', ?, ?, 'prompt')", (sid, now, sha))
        for seq in range(2, messages + 2):
            role = "user" if seq % 2 == 0 else "assistant"
            message_id = conn.execute("INSERT INTO messages (session_id, seq, kind, role, created_at) "
                                      "VALUES (?, ?, 'message', ?, ?)", (sid, seq, role, now + seq)).lastrowid
            conn.execute("INSERT INTO parts (message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', "
                         "'plain', ?)", (message_id, f"{sid} body {seq}"))
            if blob is not None and seq == 2:
                digest = f"{abs(hash(blob)) % (1 << 60):064x}"
                conn.execute("INSERT OR IGNORE INTO pl.payloads (sha256, size, media_type, data, created_at) "
                             "VALUES (?, ?, 'text/plain', ?, ?)", (digest, len(blob), blob, now))
                conn.execute("INSERT INTO parts (message_id, ordinal, kind, format, blob_sha256) "
                             "VALUES (?, 1, 'text', 'plain', ?)", (message_id, digest))
        conn.execute("INSERT INTO usage (session_id, entry, at, input_tokens) VALUES (?, 'call', ?, 7)", (sid, now))
        if ledger:
            conn.execute("INSERT INTO turns (id, session_id, ordinal, principal_id, request_id, intent, status, "
                         "payload_json, payload_digest, admitted_at) VALUES (?, ?, 1, 'uid:1', 'r', 'queue', "
                         "'queued', '{}', '', ?)", (f"t-{sid}", sid, now))
        conn.execute("COMMIT")


@pytest.fixture(autouse=True)
def _patient_holder_scans(monkeypatch: pytest.MonkeyPatch) -> None:
    # the descriptor scan walks every process on the host; a loaded test host may need more than its 5 s budget
    monkeypatch.setattr(_holders, "_DARWIN_SCAN_TIMEOUT_S", 60.0)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return _store(tmp_path / "home")


def _admin(db: Path, *, read_only: bool = False) -> V2StoreAdmin:
    return V2StoreAdmin(db, read_only=read_only)


def _repair(db: Path, *, read_only: bool = False) -> V2ProfileRepairAdmin:
    return V2ProfileRepairAdmin(db, read_only=read_only)


# ------------------------------------------------------------------ the doors

def test_the_doors_register_and_earn_physical_admin(tmp_path: Path):
    backend = _backend.SQLiteV2Backend({})
    assert backend.capabilities.physical_admin is True
    store_admin = backend.open_store_admin(tmp_path / "state.db", read_only=False)
    assert isinstance(store_admin, V2StoreAdmin) and isinstance(store_admin, StoreAdmin)
    assert store_admin.read_only is False and store_admin.db_path == tmp_path / "state.db"
    assert isinstance(V2ProfileRepairAdmin(tmp_path / "state.db"), ProfileRepairAdmin)
    assert PHYSICAL_ADMIN == "physical_admin"


def test_the_admin_package_declares_every_statement_it_runs():
    names = {s.name for s in sql_registry.all_statements()
             if (s.module or "").startswith("persistence.sqlite_v2.admin")}
    assert {"admin.count.sessions", "admin.profile.keyed", "admin.profile.route", "admin.restore.raise_epoch",
            "admin.recover.read.messages", "admin.recover.write.messages", "admin.profile.move.insert.messages",
            "admin.profile.namespace_receipts"} <= names
    # every state.db table the salvage copies, the losable runtime tables aside, has its read and write declared
    copied = {name.removeprefix("admin.recover.read.") for name in names if name.startswith("admin.recover.read.")}
    assert {"sessions", "messages", "parts", "usage", "turns", "routes", "state_meta", "store"} <= copied
    assert not copied & {"backends", "session_runtime", "subscription_runtime", "hygiene_runtime"}


# ------------------------------------------------------------------ doctor

def test_a_quiet_store_reads_healthy(db: Path):
    admin = _admin(db)
    assert admin.integrity_check() == "ok"
    assert admin.opens_cleanly() is None
    assert admin.write_health_reason(should_fix=False) is None
    assert admin.has_structural_damage() is False
    assert admin.journal_mode() == "wal"
    assert admin.schema_drift_reason() is None
    assert admin.foreign_holders() == []
    assert admin.held_refusal(command="optimize-storage") is None
    assert admin.live_writer_holds() is False
    stats = admin.stats()
    assert stats["sessions"] == 0 and stats["messages"] == 0 and stats["journal_mode"] == "wal"
    assert set(stats["files"]) == set(FILES)
    assert stats["fts_tables"] == {"search_msg": True, "search_trigram": True}


def test_an_absent_store_answers_without_creating_files(tmp_path: Path):
    db = tmp_path / "none" / "state.db"
    admin = _admin(db, read_only=True)
    assert admin.integrity_check() == "absent"
    assert admin.opens_cleanly() is None
    assert admin.journal_mode() is None
    assert admin.change_stamp() is None
    assert admin.freelist_ratio() is None and admin.logical_size_bytes() is None
    assert admin.session_row_counts() is None
    assert not db.parent.exists()


def test_a_live_writer_in_this_process_is_seen(db: Path):
    holder = _registry.acquire(db)
    try:
        assert _admin(db).live_writer_holds() is True
        report = _admin(db).repair_schema()
        assert report == {"repaired": False, "strategy": None, "backup_path": None, "error": None}
    finally:
        _registry.release(holder)
    assert _admin(db).live_writer_holds() is False


def test_projections_damage_is_rebuildable_and_never_structural(db: Path):
    projections = db.with_name("projections.db")
    _wreck(projections)
    admin = _admin(db)
    answer = admin.integrity_check()
    assert answer.startswith("projections.db: ") and answer.endswith(" (rebuildable)")
    assert admin.has_structural_damage() is False
    report = admin.repair_schema()
    assert report["repaired"] is True and report["strategy"] == "rebuild_projections" and report["error"] is None
    assert Path(report["backup_path"]).exists()
    StoreHolder(db, read_only=True).close()           # recreated empty: a command that only reads opens the store
    assert admin.integrity_check() == "ok"


def test_repair_creates_a_missing_projections_file(db: Path):
    db.with_name("projections.db").unlink()
    report = _admin(db).repair_schema()
    assert report == {"repaired": True, "strategy": "rebuild_projections", "backup_path": None, "error": None}
    StoreHolder(db, read_only=True).close()
    for name in ("payloads.db", "projections.db"):    # nothing can rebuild the bodies: the report says so
        db.with_name(name).unlink()
    report = _admin(db).repair_schema()
    assert report["repaired"] is False and "payloads.db is missing" in report["error"]


def test_a_store_that_may_not_create_projections_leaves_no_blank_one(tmp_path: Path, db: Path,
                                                                     monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.admin import _base

    projections, snapshot = db.with_name("projections.db"), tmp_path / "copy.db"
    _seed(db, "s1")
    assert _admin(db).backup_to(snapshot)
    _raw(db, "UPDATE sessions SET title = 'later'")

    def refuse(_path):                                    # step 1, where WAL is off: the new file stays blank
        projections.write_bytes(b"")
        raise sqlite3.OperationalError("a sqlite-v2 store runs only in SQLite's WAL mode")
    monkeypatch.setattr(_base, "StoreHolder", refuse)
    assert _admin(db).restore_from(snapshot) is True      # the record is back, whatever the derived file does
    assert _raw(db, "SELECT title FROM sessions") == [(None,)] and not projections.exists()
    report = _admin(db).repair_schema()
    assert report["repaired"] is False and "WAL mode" in report["error"] and not projections.exists()


def test_record_damage_is_structural_and_not_schema_repaired(db: Path):
    _seed(db, "s1", messages=40)
    _wreck(db)
    admin = _admin(db)
    assert admin.has_structural_damage() is True
    assert admin.integrity_check() != "ok"
    report = admin.repair_schema()
    assert report["repaired"] is False and "hermes sessions recover" in report["error"]


def test_the_integrity_check_honours_its_deadline(db: Path, monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.admin import _doctor

    monkeypatch.setattr(_doctor, "_PROGRESS_OPS", 1)                 # poll the deadline on every VM step
    _seed(db, "s1", messages=40)
    assert _admin(db).integrity_check(deadline_s=0) == "check-incomplete: exceeded 0s"


def test_the_journal_mode_stays_wal(db: Path):
    admin = _admin(db)
    with pytest.raises(PermanentStoreError, match="WAL mode only"):
        admin.set_journal_mode("delete")
    assert admin.set_journal_mode("wal") == ("wal", "wal")
    with pytest.raises(PermanentStoreError, match="needs a writable store admin"):
        _admin(db, read_only=True).set_journal_mode("wal")


def test_a_single_file_handle_takes_either_journal_mode(tmp_path: Path):
    other = tmp_path / "kanban.db"
    _raw(other, "PRAGMA journal_mode = WAL")
    _raw(other, "CREATE TABLE t (x)")
    admin = _admin(other)
    assert admin.set_journal_mode("delete") == ("wal", "delete")
    assert admin.journal_mode() == "delete"
    assert admin.set_journal_mode("delete") == ("delete", "delete")
    assert admin.set_journal_mode("wal") == ("delete", "wal")


def test_the_exclusive_repair_guard_excludes_other_openers(db: Path):
    admin = _admin(db)
    with admin.exclusive_repair_guard() as guard:
        guard.wal_checkpoint_passive()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with closing(sqlite3.connect(str(db), timeout=0)) as other:
                other.execute("SELECT COUNT(*) FROM sessions").fetchone()
        with pytest.raises(StoreContention):
            with admin.exclusive_repair_guard():
                pass


def test_a_write_probe_that_cannot_take_the_lock_is_unavailable_not_damage(db: Path):
    with closing(sqlite3.connect(str(db), isolation_level=None)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        answer = _admin(db).opens_cleanly()
        blocker.execute("ROLLBACK")
    assert isinstance(answer, HealthCheckUnavailable)


def test_a_foreign_process_is_a_holder(db: Path):
    code = (f"import os, sqlite3, sys; c = sqlite3.connect({str(db)!r}); c.execute('SELECT 1 FROM store').fetchall(); "
            "print(os.getpid(), flush=True); sys.stdin.readline()")
    child = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        pid = int(child.stdout.readline())                # child.pid is a launcher's in a Windows virtual environment
        admin = _admin(db)
        holders = admin.foreign_holders()
        assert pid in {found for found, _path in holders}, holders
        assert admin.live_writer_holds() is True
        refusal = admin.held_refusal(command="optimize-storage")
        assert refusal is not None and f"PID {pid}" in refusal
        assert pid in {found for found, _path in admin.vacuum_blockers()}
        count = admin.holder_count()                      # not known on Windows, as on the current store
        assert count is None if sys.platform == "win32" else count >= 1
    finally:
        child.stdin.close()
        child.wait(timeout=10)


@pytest.mark.platforms("windows")
def test_the_holder_check_of_all_three_files_is_quick_on_windows(db: Path):
    code = (f"import os, sqlite3, sys; c = sqlite3.connect({str(db)!r}); c.execute('SELECT 1 FROM store').fetchall(); "
            "print(os.getpid(), flush=True); sys.stdin.readline()")
    child = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        pid = int(child.stdout.readline())
        started = time.monotonic()
        refusal = _admin(db).held_refusal(command="repair")
        took = time.monotonic() - started
    finally:
        child.stdin.close()
        child.wait(timeout=10)
    assert refusal is not None and f"PID {pid}" in refusal
    assert took < 4, f"{took:.1f} s"                      # an open-file walk took about 5 s for each of the three
    assert _admin(db).held_refusal(command="repair") is None


@pytest.mark.platforms("posix")                       # Windows refuses to unlink an open file
def test_an_unlinked_wal_generation_is_a_deleted_sidecar_holder(tmp_path: Path):
    db = tmp_path / "loose.db"
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("CREATE TABLE t (x)")
        conn.execute("INSERT INTO t VALUES (1)")
        holder = open(f"{db}-wal", "rb")                # this process keeps the old generation open
        try:
            os.unlink(f"{db}-wal")
            Path(f"{db}-wal").write_bytes(b"")          # a new generation takes the name
            found = _holders.deleted_sidecar_holders(db)
            assert (os.getpid(), str(Path(os.path.realpath(db))) + "-wal") in {
                (pid, path.removesuffix(" (deleted)")) for pid, path in found}
        finally:
            holder.close()


# ------------------------------------------------------------------ maintenance

def test_vacuum_merges_the_indexes_and_reports_the_page_facts(db: Path):
    _seed(db, "s1", messages=30)
    admin = _admin(db)
    assert 0.0 <= (admin.freelist_ratio() or 0.0) < 1.0
    assert (admin.logical_size_bytes() or 0) >= 3 * 4096
    assert admin.vacuum() == 2
    assert admin.freelist_ratio() == 0.0
    with pytest.raises(PermanentStoreError):
        _admin(db, read_only=True).vacuum()


def test_the_search_layout_is_the_declared_one(db: Path):
    admin = _admin(db)
    assert admin.fts_layout_drift() == []
    assert admin.fts_storage_notice() == {"drift": [], "legacy_inline": False, "interrupted": False}
    assert admin.fts_optimize_available() is False
    assert admin.optimize_fts_storage(vacuum=False) == {"optimized": 2, "vacuumed": False}
    with closing(sqlite3.connect(str(db.with_name("projections.db")), isolation_level=None)) as conn:
        conn.execute("DROP TABLE search_trigram")
    assert admin.fts_layout_drift() == ["search_trigram"]


def test_schema_drift_names_the_file_and_rebuilds_projections(db: Path):
    with closing(sqlite3.connect(str(db.with_name("projections.db")), isolation_level=None)) as conn:
        conn.execute("DROP TABLE search_purge")
    admin = _admin(db)
    assert admin.schema_drift_reason() == "projections.db: no such table: search_purge"
    assert admin.reconcile_drift_for_browse() is False
    report = admin.repair_declarative_schema(backup=False)
    assert report == {"repaired": True, "strategy": "rebuild_projections", "backup_path": None, "error": None}
    assert admin.schema_drift_reason() is None
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("DROP TABLE chat_labels")
    assert admin.schema_drift_reason() == "state.db: no such table: chat_labels"
    assert "one schema version" in admin.repair_declarative_schema()["error"]


def test_the_auto_maintenance_lock_is_exclusive(db: Path):
    admin = _admin(db)
    handle = admin.try_acquire_auto_maintenance_lock()
    assert handle is not None
    try:
        assert admin.try_acquire_auto_maintenance_lock() is None
    finally:
        admin.release_auto_maintenance_lock(handle)
    again = admin.try_acquire_auto_maintenance_lock()
    assert again is not None
    admin.release_auto_maintenance_lock(again)


def test_the_change_stamp_moves_with_the_record(db: Path):
    admin = _admin(db)
    before = admin.change_stamp()
    probe = db.with_name("clock-probe")

    def file_clock_passed() -> bool:
        probe.touch()
        return probe.stat().st_mtime_ns > before

    wait_until(file_clock_passed, what="the file timestamp clock to pass the first stamp")
    _seed(db, "s1")
    assert admin.change_stamp() > before


# ------------------------------------------------------------------ backup and restore

def test_a_bundle_backup_restores_the_store(tmp_path: Path, db: Path):
    _seed(db, "keep", blob=b"x" * 70_000)
    bundle = tmp_path / "bundle" / "state.db"
    bundle.parent.mkdir()
    admin = _admin(db)
    assert admin.backup_to(bundle) is True
    assert {p.name for p in bundle.parent.iterdir() if not p.name.endswith(("-wal", "-shm"))} == set(FILES)
    _seed(db, "later")
    calls: list[str] = []
    assert admin.restore_from(bundle, before_publish=lambda: calls.append("hook")) is True
    assert calls == ["hook"]
    assert [r[0] for r in _raw(db, "SELECT id FROM sessions ORDER BY id")] == ["keep"]
    assert _admin(db).integrity_check() == "ok"
    holder = StoreHolder(db, read_only=True)                       # the restored files open as one store
    holder.close()


def test_a_single_file_copy_holds_only_the_record(tmp_path: Path, db: Path):
    copy = tmp_path / "copy.db"
    assert _admin(db).backup_to(copy) is True
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["copy.db"]
    assert _admin(db).verify_file(copy)["valid"] is True


def test_a_restore_keeps_the_destination_epoch_floor(tmp_path: Path, db: Path):
    bundle = tmp_path / "b" / "state.db"
    bundle.parent.mkdir()
    _raw(db, "INSERT INTO epochs (epoch, instance_id, started_at) VALUES (1, 'a', 0)")
    assert _admin(db).backup_to(bundle)
    _raw(db, "INSERT INTO epochs (epoch, instance_id, started_at) VALUES (5, 'b', 0)")
    assert _admin(db).restore_epoch_floor() == 5
    assert _admin(db).restore_from(bundle) is True
    assert _admin(db).restore_epoch_floor() == 5
    assert _raw(bundle, "SELECT MAX(epoch) FROM epochs") == [(1,)]            # the snapshot is never modified


def test_a_failing_before_publish_publishes_nothing(tmp_path: Path, db: Path):
    bundle = tmp_path / "b" / "state.db"
    bundle.parent.mkdir()
    assert _admin(db).backup_to(bundle)
    _seed(db, "after")

    def refuse() -> None:
        raise RuntimeError("no")

    assert _admin(db).restore_from(bundle, before_publish=refuse) is False
    assert _raw(db, "SELECT id FROM sessions") == [("after",)]


def test_a_restore_refuses_an_open_store_and_a_foreign_file(tmp_path: Path, db: Path):
    bundle = tmp_path / "b" / "state.db"
    bundle.parent.mkdir()
    assert _admin(db).backup_to(bundle)
    holder = _registry.acquire(db)
    try:
        assert _admin(db).restore_from(bundle) is False
    finally:
        _registry.release(holder)
    other = tmp_path / "other.db"
    _raw(other, "CREATE TABLE t (x)")
    assert _admin(db).restore_from(other) is False
    with pytest.raises(PermanentStoreError):
        _admin(db, read_only=True).restore_from(bundle)


def test_a_restore_from_another_store_drops_its_mismatched_projections(tmp_path: Path, db: Path):
    other = _store(tmp_path / "other")
    _seed(other, "theirs")
    copy = tmp_path / "copy" / "state.db"
    copy.parent.mkdir()
    assert _admin(other).backup_to(copy)
    copy.with_name("projections.db").unlink()
    assert _admin(db).restore_from(copy) is True
    # recreated empty for the restored store, so a command that only reads opens it at once
    with closing(StoreHolder(db, read_only=True)._new_reader()) as conn:
        assert conn.execute("SELECT id FROM sessions").fetchall() == [("theirs",)]


def _modes(db: Path) -> dict[str, int]:
    return {name: stat.S_IMODE(db.with_name(name).stat().st_mode) for name in FILES}


def _delete_store(db: Path) -> None:
    for name in FILES:
        for suffix in ("", "-wal", "-shm"):
            db.with_name(name + suffix).unlink(missing_ok=True)


@pytest.fixture
def common_umask() -> Iterator[None]:
    """The usual umask, under which SQLite creates 0644 files."""
    previous = os.umask(0o022)
    yield
    os.umask(previous)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("with_projections", [True, False])
@pytest.mark.parametrize(("live_mode", "snapshot_mode", "expected"), [
    (0o600, 0o644, 0o600), (None, 0o644, 0o600), (0o660, 0o660, 0o660), (0o644, 0o644, 0o640)])
def test_a_restore_never_widens_a_file_of_the_store(tmp_path: Path, db: Path, common_umask: None, live_mode: int | None,
                                                    snapshot_mode: int, expected: int, with_projections: bool):
    bundle = tmp_path / "b" / "state.db"
    bundle.parent.mkdir()
    assert _admin(db).backup_to(bundle)
    if not with_projections:
        bundle.with_name("projections.db").unlink()
    for path in bundle.parent.iterdir():
        path.chmod(snapshot_mode)
    if live_mode is None:
        _delete_store(db)
    else:
        for name in FILES:
            db.with_name(name).chmod(live_mode)
    assert _admin(db).restore_from(bundle) is True
    # recreating projections.db opens the store writable, which makes every file owner-only
    assert _modes(db) == dict.fromkeys(FILES, expected if with_projections else 0o600)


@pytest.mark.platforms("posix")
def test_a_stopped_restore_of_a_missing_store_stays_owner_only(tmp_path: Path, db: Path, common_umask: None):
    bundle = tmp_path / "b" / "state.db"
    bundle.parent.mkdir()
    assert _admin(db).backup_to(bundle)
    for path in bundle.parent.iterdir():
        path.chmod(0o644)
    _delete_store(db)

    def stop() -> None:
        raise RuntimeError("stopped")

    assert _admin(db).restore_from(bundle, before_publish=stop) is False
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    assert _admin(db).restore_from(bundle) is True
    assert _modes(db) == dict.fromkeys(FILES, 0o600)


@pytest.mark.platforms("posix")
def test_a_new_store_and_a_recovered_one_are_owner_only(tmp_path: Path, common_umask: None):
    db = _store(tmp_path / "new")
    assert _modes(db) == dict.fromkeys(FILES, 0o600)
    _seed(db, "s1", blob=b"x" * 70_000)
    output = tmp_path / "recovered.db"
    report = _admin(db).recover_transcripts(db, output)
    assert {stat.S_IMODE(Path(path).stat().st_mode) for path in (output, report["payloads_output"])} == {0o600}


def test_the_preflight_snapshot_keeps_the_newest_two(db: Path):
    admin = _admin(db)
    paths = []
    for _ in range(3):
        result = admin.preflight_backup()
        paths.append(Path(result["path"]))
        assert result["bytes"] == paths[-1].stat().st_size
        wait_past(time.time())                               # the next snapshot's name holds a later microsecond
    kept = sorted(db.parent.glob("state.db.pre-update-emergency-*.bak"))
    assert kept == sorted(paths[1:])
    assert all(p.with_name(p.name + ".payloads.db").exists() for p in kept)
    assert not paths[0].with_name(paths[0].name + ".payloads.db").exists()
    assert _admin(db.parent / "x" / "state.db").preflight_backup()["path"] is None


def test_the_row_counts_and_ledger_probes(tmp_path: Path, db: Path):
    _seed(db, "s1", messages=3)
    admin = _admin(db)
    assert admin.session_row_counts() == (1, 3)
    assert admin.session_row_count() == 1
    assert admin.has_runtime_ledger_table(db) is True
    assert admin.has_runtime_ledger_rows(db) is False
    _seed(db, "s2", ledger=True)
    assert admin.has_runtime_ledger_rows(db) is True
    legacy = tmp_path / "legacy.db"
    _raw(legacy, "CREATE TABLE sessions (id TEXT)")
    assert admin.has_runtime_ledger_rows(legacy) is False
    with pytest.raises(PermanentStoreError):
        admin.has_runtime_ledger_table(legacy)
    assert _admin(legacy).session_row_counts() is None


# ------------------------------------------------------------------ recovery

def test_recovery_salvages_every_record_row_into_a_new_store(tmp_path: Path, db: Path):
    _seed(db, "s1", messages=5, blob=b"y" * 100)
    _seed(db, "s2", messages=2, parent="s1")
    _raw(db, "INSERT INTO epochs (epoch, instance_id, started_at) VALUES (3, 'i', 0)")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    progress: list[dict] = []
    report = _admin(db).recover_transcripts(db, out, chunk_size=2, progress_cb=progress.append)
    assert report["complete"] is True and report["verified"] is True and report["partial"] is False
    assert report["payloads"] == "copied" and report["source_unchanged"] is True
    assert any(p["table"] == "messages" for p in progress)
    for table in ("sessions", "messages", "parts", "usage", "links", "epochs", "store"):
        assert _raw(out, f"SELECT COUNT(*) FROM {table}") == _raw(db, f"SELECT COUNT(*) FROM {table}")
    assert _raw(out, "SELECT store_id FROM store") == _raw(db, "SELECT store_id FROM store")
    from persistence.sqlite_v2 import _ddl

    with closing(sqlite3.connect(str(out))) as conn:                 # a whole sqlite-v2 record
        _ddl.check_stamp(conn, "state.db")
        assert _ddl.schema_drift(conn, "state.db") is None
    inspect = _admin(db).recover_transcripts(db, out, inspect_only=True)
    assert inspect["recoverable"] is True
    assert inspect["tables"]["messages"]["rows"] == _raw(db, "SELECT COUNT(*) FROM messages")[0][0] == 9


def test_recovery_of_a_store_with_unreadable_tables_refuses(tmp_path: Path):
    source = tmp_path / "state.db"
    _raw(source, "CREATE TABLE sessions (id TEXT)")
    from persistence.core.admin import SessionRecoverySourceError

    with pytest.raises(SessionRecoverySourceError, match="^Required canonical tables are not readable: "):
        V2StoreAdmin.recover_transcripts(source, tmp_path / "out.db")
    assert not (tmp_path / "out.db").exists()


# ------------------------------------------------------------------ profile repair: finders

@pytest.fixture
def keyed(db: Path) -> Path:
    _seed(db, "a1", key="agent:main:telegram:dm:1", profile="work", chat_id="c1")     # mislabelled default
    _seed(db, "b1", key="agent:work:telegram:dm:2", profile="work", chat_id="c1")     # foreign to default
    _seed(db, "b2", key="agent:work:telegram:dm:3", profile=None, chat_id="c2", parent="a1")  # crossed parent
    _seed(db, "c1", key=None, source="cli")
    return db


def test_the_finders_name_each_crossing(keyed: Path):
    found = _repair(keyed, read_only=True).find_crossed_profile_sessions("default")
    assert [r["id"] for r in found["mislabelled"]] == ["a1"]
    assert found["mislabelled"][0] == {"id": "a1", "session_key": "agent:main:telegram:dm:1",
                                       "profile_name": "work", "key_profile": "default"}
    assert [(r["id"], r["message_count"], r["ledgered"]) for r in found["foreign"]] == [("b1", 2, False),
                                                                                       ("b2", 2, False)]
    assert found["crossed_parents"] == [{"id": "b2", "key_profile": "work", "parent_session_id": "a1",
                                         "parent_profile": "default"}]
    assert _repair(keyed).key_profiles_for_chat("Telegram", "c1") == {"default", "work"}
    assert _repair(keyed).count_messages_all("a1") == 3


def test_an_absent_store_answers_every_finder_empty(tmp_path: Path):
    repair = _repair(tmp_path / "gone" / "state.db", read_only=True)
    assert repair.find_crossed_profile_sessions("default") == {"mislabelled": [], "foreign": [],
                                                                "crossed_parents": []}
    assert repair.list_gateway_routing_rows() == []
    assert repair.gateway_routing_row("s", ["k"]) is None
    assert repair.stale_legacy_receipt_ids("work") == []
    assert repair.find_profile_less_telegram_topic_rows() == []
    assert repair.count_messages_all("x") == 0
    assert repair.key_profiles_for_chat("telegram", "c") == set()
    assert repair.export_session_for_move("x") is None
    assert not (tmp_path / "gone").exists()


def test_relabel_and_sever_settle_the_crossings(keyed: Path):
    repair = _repair(keyed)
    assert repair.relabel_sessions_to_key_profile(["a1", "b1", "c1", "nope"]) == 1
    assert _raw(keyed, "SELECT profile_name FROM session_origins WHERE session_id = 'a1'") == [("default",)]
    assert repair.relabel_sessions_to_key_profile(["a1"]) == 0
    assert repair.sever_crossed_parents(["b2", "b1"]) == 1
    assert _raw(keyed, "SELECT kind, from_session_id FROM links WHERE session_id = 'b2'") == [("continuation", None)]
    assert repair.find_crossed_profile_sessions("default")["crossed_parents"] == []
    assert repair.relabel_sessions_to_key_profile([]) == 0 and repair.sever_crossed_parents([]) == 0


def _route(db: Path, scope: str, key: str, entry: dict) -> None:
    _raw(db, "INSERT INTO routes (route_scope, session_key, entry_text, session_ref, updated_at) "
             "VALUES (?, ?, ?, ?, 1.0)", (scope, key, json.dumps(entry), entry.get("session_id")))


def test_routing_rows_are_listed_read_moved_and_deleted(tmp_path: Path, db: Path):
    _route(db, "s", "agent:main:telegram:dm:9", {"session_id": "x9"})
    _route(db, "s", "agent:work:telegram:dm:9", {"session_id": "y9"})
    repair = _repair(db)
    rows = repair.list_gateway_routing_rows()
    assert [(r["scope"], r["session_key"]) for r in rows] == [("s", "agent:main:telegram:dm:9"),
                                                              ("s", "agent:work:telegram:dm:9")]
    assert set(rows[0]) == {"scope", "session_key", "entry_json", "updated_at"}
    # MD-15: the first of the keys, in order, holding a row under the scope
    assert repair.gateway_routing_row("s", ["missing", "agent:work:telegram:dm:9",
                                            "agent:main:telegram:dm:9"])["session_key"] == "agent:work:telegram:dm:9"
    assert repair.gateway_routing_row("other", ["agent:work:telegram:dm:9"]) is None
    target = _store(tmp_path / "target")
    adopt = [(r["scope"], r["session_key"], r["entry_json"], r["updated_at"]) for r in rows]
    assert _repair(target).insert_gateway_routing_rows_if_absent(adopt + [("s", "bad", "not json", 1.0)]) == 2
    assert _repair(target).insert_gateway_routing_rows_if_absent(adopt) == 0
    assert _raw(target, "SELECT session_ref FROM routes ORDER BY session_key") == [("x9",), ("y9",)]
    assert repair.delete_gateway_routing_rows([("s", "agent:main:telegram:dm:9"), ("s", "nope")]) == 1
    assert len(repair.list_gateway_routing_rows()) == 1


def test_stale_legacy_receipts_are_found_and_rekeyed(db: Path):
    _seed(db, "w1", key="agent:work:local:dm:w1", profile="work")
    _seed(db, "w2", key="agent:work:local:dm:w2", profile="work")
    _seed(db, "w3", key="agent:work:local:dm:w3", profile="work")
    _raw(db, "INSERT INTO receipts (key, kind, session_id, result_json, created_at) "
             "VALUES ('create:w1', 'create', 'w1', ?, 0)", (json.dumps({"route": "agent:main:local:dm:w1"}),))
    _raw(db, "INSERT INTO state_meta (key, value) VALUES ('gateway.api.binding.v1.w2', ?)",
         (json.dumps({"route": "agent:main:api:w2", "entry": {"session_key": "agent:main:api:w2"}}),))
    _raw(db, "INSERT INTO state_meta (key, value) VALUES ('gateway.local_policy.v1:w3', ?)",
         (json.dumps({"route": "agent:work:local:dm:w3"}),))
    repair = _repair(db)
    # MD-15: sessions already on the profile's namespace whose receipt still routes the legacy namespace
    assert repair.stale_legacy_receipt_ids("work") == ["w1", "w2"]
    assert repair.stale_legacy_receipt_ids("default") == []
    _route(db, "s", "agent:main:api:w2", {"session_key": "agent:main:api:w2", "origin": {"profile": "default"}})
    assert repair.rekey_legacy_main_sessions(["w1", "w2"], "work") == 0           # the keys moved already
    assert repair.stale_legacy_receipt_ids("work") == []
    receipt = json.loads(_raw(db, "SELECT value FROM state_meta WHERE key = 'gateway.api.binding.v1.w2'")[0][0])
    assert receipt == {"route": "agent:work:api:w2", "entry": {"session_key": "agent:work:api:w2"}}
    entry = json.loads(_raw(db, "SELECT entry_text FROM routes WHERE session_key = 'agent:work:api:w2'")[0][0])
    assert entry == {"session_key": "agent:work:api:w2", "origin": {"profile": "work"}}


def test_an_api_chats_binding_receipt_moves_with_its_key(db: Path):
    from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed_text

    legacy, moved = "agent:main:api_server:dm:c", "agent:work:api_server:dm:c"
    binding = json.dumps({"session_id": "api", "route": legacy, "entry": {
        "session_key": legacy, "session_id": "api", "origin": {"platform": "api_server", "profile": "default"}}})
    _seed(db, "api", key=legacy, source="api_server", chat_id="c")
    _raw(db, f"INSERT INTO receipts (key, kind, session_id, result_json, created_at, {', '.join(RECEIPT_TYPED)}) "
             f"VALUES ('bind:api', 'bind', 'api', ?, 0, {', '.join('?' * len(RECEIPT_TYPED))})",
         (binding, *receipt_typed_text(binding)))
    repair = _repair(db)
    assert repair.rekey_legacy_main_sessions(["api"], "work") == 1

    def stored() -> tuple[str, dict, str]:
        [(key,)] = _raw(db, "SELECT session_key FROM session_origins WHERE session_id = 'api'")
        [(text, route)] = _raw(db, "SELECT result_json, r_route FROM receipts WHERE key = 'bind:api'")
        return key, json.loads(text), route
    key, receipt, route = stored()
    assert key == receipt["route"] == receipt["entry"]["session_key"] == route == moved
    assert receipt["entry"]["origin"]["profile"] == "work"
    # What an earlier rekey of only the key left behind is found, and settled by running the repair again.
    _raw(db, "UPDATE receipts SET result_json = ?, r_route = ? WHERE key = 'bind:api'", (binding, legacy))
    assert repair.stale_legacy_receipt_ids("work") == ["api"]
    assert repair.rekey_legacy_main_sessions(["api"], "work") == 0
    assert repair.stale_legacy_receipt_ids("work") == [] and stored() == (key, receipt, route)


def test_legacy_main_keys_move_to_the_profile_namespace_in_one_transaction(db: Path):
    _seed(db, "m1", key="agent:main:telegram:dm:5", profile=None)
    _route(db, "s", "agent:main:telegram:dm:5", {"session_key": "agent:main:telegram:dm:5"})
    _route(db, "t", "agent:main:telegram:dm:5", {"session_key": "agent:main:telegram:dm:5"})
    _route(db, "t", "agent:main~:telegram:dm:5", {"session_key": "agent:main~:telegram:dm:5", "kept": True})
    assert _repair(db).rekey_legacy_main_sessions(["m1"], "main") == 1
    assert _raw(db, "SELECT session_key, profile_name, json_extract(origin_text, '$.profile') FROM session_origins "
                    "WHERE session_id = 'm1'") == [("agent:main~:telegram:dm:5", "main", "main")]
    rows = _raw(db, "SELECT route_scope, session_key, json_extract(entry_text, '$.kept') FROM routes "
                    "ORDER BY route_scope")
    assert rows == [("s", "agent:main~:telegram:dm:5", None), ("t", "agent:main~:telegram:dm:5", 1)]
    assert _repair(db).rekey_legacy_main_sessions([], "main") == 0


def test_profile_less_topic_rows_are_relabelled(db: Path):
    _seed(db, "t1", key="agent:work:telegram:dm:1", profile="work")
    for thread, key in (("1", "agent:work:telegram:dm:1"), ("2", "agent:work:telegram:dm:1"),
                        ("3", "agent:main:telegram:dm:1")):
        _raw(db, "INSERT INTO topic_bindings (profile_name, chat_id, thread_id, user_id, session_key, session_id, "
                 "linked_at, updated_at) VALUES ('default', 'c', ?, 'u', ?, 't1', 0, 0)", (thread, key))
    _raw(db, "INSERT INTO topic_bindings (profile_name, chat_id, thread_id, user_id, session_key, session_id, "
             "linked_at, updated_at) VALUES ('work', 'c', '2', 'u', 'agent:work:telegram:dm:1', 't1', 0, 0)")
    _raw(db, "INSERT INTO topic_modes (profile_name, chat_id, user_id, activated_at, updated_at) "
             "VALUES ('default', 'c', 'u', 0, 0)")
    repair = _repair(db)
    rows = repair.find_profile_less_telegram_topic_rows()
    assert [(r["thread_id"], r["key_profile"]) for r in rows] == [("1", "work"), ("2", "work")]
    assert repair.relabel_telegram_topic_rows(rows) == {"bindings_relabelled": 1, "bindings_duplicates_removed": 1,
                                                        "mode_rows_relabelled": 1}
    assert _raw(db, "SELECT profile_name, thread_id FROM topic_bindings ORDER BY profile_name, thread_id") == [
        ("default", "3"), ("work", "1"), ("work", "2")]
    assert _raw(db, "SELECT profile_name FROM topic_modes") == [("work",)]
    assert repair.relabel_telegram_topic_rows([]) == {"bindings_relabelled": 0, "bindings_duplicates_removed": 0,
                                                      "mode_rows_relabelled": 0}


# ------------------------------------------------------------------ profile repair: the move

def test_a_session_moves_between_two_stores_with_its_bodies(tmp_path: Path, db: Path):
    _seed(db, "mv", key="agent:work:telegram:dm:7", profile="default", title="Shared", blob=b"z" * 90_000,
          messages=4)
    target = _store(tmp_path / "target")
    _seed(target, "resident", title="Shared")
    payload = _repair(db).export_session_for_move("mv")
    assert payload is not None and payload["session"]["parent_session_id"] is None
    assert len(payload["messages"]) == _repair(db).count_messages_all("mv") == 5
    assert len(payload["payloads"]) == 1
    assert _repair(target).import_moved_session(payload, profile_name="work") == "imported"
    assert _repair(target).import_moved_session(payload, profile_name="work") == "present"
    assert _repair(target).count_messages_all("mv") == 5
    assert _raw(target, "SELECT title FROM sessions WHERE id = 'mv'") == [("Shared (mv)",)]
    assert _raw(target, "SELECT title FROM sessions WHERE id = 'resident'") == [("Shared",)]
    assert _raw(target, "SELECT profile_name FROM session_origins WHERE session_id = 'mv'") == [("work",)]
    bodies = _raw(target, "SELECT p.body FROM messages m JOIN parts p ON p.message_id = m.id "
                          "WHERE m.session_id = 'mv' AND p.body IS NOT NULL ORDER BY m.seq")
    assert [b[0] for b in bodies] == [f"mv body {seq}" for seq in range(2, 6)]
    sha = _raw(target, "SELECT p.blob_sha256 FROM messages m JOIN parts p ON p.message_id = m.id "
                       "WHERE m.session_id = 'mv' AND p.blob_sha256 IS NOT NULL")[0][0]
    assert _raw(target.with_name("payloads.db"), "SELECT size FROM payloads WHERE sha256 = ?", (sha,)) == [(90_000,)]
    assert _raw(target, "PRAGMA foreign_key_check") == []
    assert _raw(target, "SELECT input_tokens FROM usage WHERE session_id = 'mv'") == [(7,)]


def test_a_ledgered_session_never_moves(db: Path):
    _seed(db, "busy", key="agent:work:telegram:dm:1", ledger=True)
    with pytest.raises(SessionLedgered):
        _repair(db).export_session_for_move("busy")
    assert _repair(db).export_session_for_move("nope") is None


def test_the_moved_source_is_deleted_through_the_delete_engine(db: Path):
    require_implemented("housekeeping.delete_engine")
    _seed(db, "gone", key="agent:work:telegram:dm:1")
    assert _repair(db).delete_moved_session("gone") is True
    assert _raw(db, "SELECT COUNT(*) FROM sessions") == [(0,)]
    assert _repair(db).delete_moved_session("gone") is False


def test_deleting_a_moved_source_detaches_its_children_without_deleting_them(db: Path):
    require_implemented("housekeeping.delete_engine")
    _seed(db, "parent", key="agent:work:telegram:dm:1")
    _seed(db, "child", key="agent:work:telegram:dm:2", parent="parent")
    _raw(db, "UPDATE links SET kind = 'delegation' WHERE session_id = 'child'")
    assert _repair(db).delete_moved_session("parent") is True
    assert _raw(db, "SELECT id FROM sessions ORDER BY id") == [("child",)]
    assert _raw(db, "SELECT session_id, kind, from_session_id FROM links") == [("child", "delegation", None)]


# ------------------------------------------------------------------ G1: statement budgets

@pytest.fixture
def counted() -> Iterator[list[str]]:
    seen: list[str] = []

    def observe(_holder_obj: Any, sql: str, _many: bool) -> None:
        if statement_counting.is_counted(sql):
            seen.append(sql)

    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


@pytest.mark.parametrize("sessions", [3, 30])
def test_the_finders_run_a_fixed_number_of_statements(tmp_path: Path, counted: list[str], sessions: int):
    db = _store(tmp_path / "s")
    for i in range(sessions):
        _seed(db, f"s{i}", key=f"agent:p{i % 3}:telegram:dm:{i}", profile="default", chat_id="c", messages=1,
              parent=f"s{i - 1}" if i else None)
    repair = _repair(db)
    budgets = {
        "find_crossed_profile_sessions": (lambda: repair.find_crossed_profile_sessions("default"), 1),
        "list_gateway_routing_rows": (repair.list_gateway_routing_rows, 1),
        "stale_legacy_receipt_ids": (lambda: repair.stale_legacy_receipt_ids("p1"), 1),
        "key_profiles_for_chat": (lambda: repair.key_profiles_for_chat("telegram", "c"), 1),
        "relabel_sessions_to_key_profile": (lambda: repair.relabel_sessions_to_key_profile(
            [f"s{i}" for i in range(sessions)]), 3),                          # + the session-list revision bump
        "sever_crossed_parents": (lambda: repair.sever_crossed_parents([f"s{i}" for i in range(sessions)]), 3),
    }
    # Hold the shared holder open so one-time open hooks (e.g. hosted-room schema probe) run before the verb budget.
    warm = _registry.acquire(db)
    try:
        for name, (verb, budget) in budgets.items():
            counted.clear()
            verb()
            assert len(counted) <= budget, (name, counted)
    finally:
        _registry.release(warm)
    assert len(repair.find_crossed_profile_sessions("default")["foreign"]) == sessions


# ------------------------------------------------------------------ the admin contracts on this backend

@pytest.fixture
def contract_backend() -> Iterator[Any]:
    from tests.contracts import _sqlite_v2_backend
    from tests.contracts._scopes import profile_scope

    scopes = (profile_scope("profile-a"), profile_scope("profile-b"))
    with _sqlite_v2_backend._open_sqlite_v2_backend(scopes) as backend:
        yield backend


def test_the_admin_contracts_hold_on_sqlite_v2(contract_backend: Any, tmp_path: Path):
    # The contract suites register sqlite-v2 only once every provider module is implemented; until then the admin
    # contract cases run here against the same contract backend.
    from tests.contracts._scopes import profile_scope
    from tests.contracts.core import (
        test_admin_doors_contract as doors, test_admin_recovery_errors_contract as recovery,
        test_admin_restore_checks_contract as restore,
    )

    scope = profile_scope("profile-a")
    assert contract_backend.capabilities.physical_admin is True
    doors.test_both_doors_answer_by_the_declared_capability(contract_backend, scope)
    cases = [(recovery.test_recovery_refusals_raise_the_contract_classes, (contract_backend, scope)),
             (recovery.test_an_unrecoverable_source_raises_the_contract_source_error, (contract_backend, scope)),
             (restore.test_the_epoch_floor_is_the_destination_runtime_epoch, (contract_backend, scope)),
             (restore.test_an_unreadable_destination_epoch_refuses_the_restore, (contract_backend,)),
             (restore.test_an_archived_copy_is_verified_offline, (contract_backend, scope))]
    for index, (case, args) in enumerate(cases):
        work = tmp_path / f"case{index}"
        work.mkdir()
        case(*args, work)


def test_a_single_file_handle_probes_and_restores_its_one_file(tmp_path: Path):
    shared = tmp_path / "shared-state.db"
    _raw(shared, "CREATE TABLE rooms (id TEXT)")
    _raw(shared, "INSERT INTO rooms VALUES ('r1')")
    admin = _admin(shared)
    assert admin.opens_cleanly() is None
    copy = tmp_path / "copy.db"
    assert admin.backup_to(copy) is True
    _raw(shared, "INSERT INTO rooms VALUES ('r2')")
    calls: list[int] = []
    assert admin.restore_from(copy, before_publish=lambda: calls.append(1)) is True
    assert calls == [1] and _raw(shared, "SELECT id FROM rooms") == [("r1",)]


# ------------------------------------------------------------------ copies, fences and salvage under concurrent writes

def _blob_refs(db: Path) -> set[str]:
    return {r[0] for r in _raw(db, "SELECT blob_sha256 FROM parts WHERE blob_sha256 IS NOT NULL")}


def _bodies(payloads: Path) -> set[str]:
    return {r[0] for r in _raw(payloads, "SELECT sha256 FROM payloads")}


def test_a_live_backup_holds_every_body_its_record_names(tmp_path: Path, db: Path, monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.admin import _backup

    _seed(db, "before", blob=b"a" * 70_000)
    real = _backup._copy_db
    copied: list[str] = []

    def copy_then_write(src: Path, dst: Path, **kwargs: Any) -> bool:
        done = real(src, dst, **kwargs)
        if src.name in ("state.db", "payloads.db"):
            copied.append(src.name)
            if len(copied) == 1:                         # a turn commits a spilled body between the two copies
                _seed(db, "during", blob=b"b" * 70_000)
        return done

    monkeypatch.setattr(_backup, "_copy_db", copy_then_write)
    bundle = tmp_path / "bundle" / "state.db"
    bundle.parent.mkdir()
    assert _admin(db).backup_to(bundle) is True
    assert _blob_refs(bundle) <= _bodies(bundle.with_name("payloads.db"))
    assert len(_blob_refs(bundle)) == 1


def test_an_emergency_snapshot_restores_with_its_bodies(db: Path):
    _seed(db, "s1", blob=b"c" * 80_000)
    snapshot = Path(_admin(db).preflight_backup()["path"])
    _raw(db.with_name("payloads.db"), "DELETE FROM payloads")
    assert _admin(db).restore_from(snapshot) is True
    assert _blob_refs(db) and _blob_refs(db) <= _bodies(db.with_name("payloads.db"))


def test_no_writer_of_the_record_commits_while_before_publish_runs(tmp_path: Path, db: Path):
    bundle = tmp_path / "b" / "state.db"
    bundle.parent.mkdir()
    assert _admin(db).backup_to(bundle)
    attempts: list[str] = []

    def write_meanwhile() -> None:
        try:
            with closing(sqlite3.connect(str(db), timeout=0, isolation_level=None)) as other:
                other.execute("INSERT INTO epochs (epoch, instance_id, started_at) VALUES (900, 'x', 0)")
            attempts.append("committed")
        except sqlite3.OperationalError as exc:
            attempts.append(str(exc))

    assert _admin(db).restore_from(bundle, before_publish=write_meanwhile) is True
    assert attempts and "locked" in attempts[0]
    assert _admin(db).restore_epoch_floor() == 0


def test_admin_writers_keep_the_wal_size_limit(tmp_path: Path):
    from persistence.sqlite_v2.admin._base import writer

    with writer(tmp_path / "x.db") as conn:
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == _holder.JOURNAL_SIZE_LIMIT


def test_recovery_carries_bodies_still_in_the_payloads_wal(tmp_path: Path, db: Path, monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.admin import _recovery

    limits: list[int] = []
    real_writer = _recovery.writer

    @contextmanager
    def watched_writer(path: Path, **kwargs: Any) -> Iterator[sqlite3.Connection]:
        with real_writer(path, **kwargs) as conn:            # the output payloads.db is written with the WAL limit
            limits.append(conn.execute("PRAGMA journal_size_limit").fetchone()[0])
            yield conn

    monkeypatch.setattr(_recovery, "writer", watched_writer)
    payloads = db.with_name("payloads.db")
    with closing(sqlite3.connect(str(payloads), isolation_level=None)) as keeper:   # holds the WAL un-checkpointed
        keeper.execute("SELECT COUNT(*) FROM payloads").fetchone()
        _seed(db, "s1", blob=b"d" * 50_000)
        assert Path(f"{payloads}-wal").stat().st_size > 0
        out = tmp_path / "out" / "state.db"
        out.parent.mkdir()
        report = _admin(db).recover_transcripts(db, out)
    assert report["payloads"] == "copied" and report["verification"]["missing_bodies"] == 0
    assert report["complete"] is True
    assert _blob_refs(out) <= _bodies(out.with_name("payloads.db"))
    assert limits == [_holder.JOURNAL_SIZE_LIMIT]


def test_recovery_never_overwrites_an_existing_payloads_db(tmp_path: Path, db: Path):
    from persistence.core.admin import SessionRecoverySafetyError

    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    out.with_name("payloads.db").write_bytes(b"keep me")
    with pytest.raises(SessionRecoverySafetyError, match="^Refusing to overwrite existing recovery output: .*payloads"):
        _admin(db).recover_transcripts(db, out)
    assert out.with_name("payloads.db").read_bytes() == b"keep me" and not out.exists()


def test_recovery_counts_rows_the_schema_rejects(tmp_path: Path, db: Path):
    from persistence.core.admin import SessionRecoverySourceError

    _seed(db, "s1", messages=3)
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("INSERT INTO messages (session_id, seq, kind, role, created_at) "
                     "VALUES ('s1', 99, 'message', 'robot', 0)")
    with pytest.raises(SessionRecoverySourceError, match="rejected by the schema"):
        _admin(db).recover_transcripts(db, tmp_path / "strict.db")
    report = _admin(db).recover_transcripts(db, tmp_path / "loose.db", allow_partial=True)
    assert report["copy"]["messages"] == {"status": "partial", "copied_rows": 4, "rejected_rows": 1}
    assert report["complete"] is False and report["partial"] is True


def test_a_moved_session_keeps_its_taken_reactions(tmp_path: Path, db: Path):
    _seed(db, "mv", key="agent:work:telegram:dm:1")
    message = _raw(db, "SELECT id FROM messages WHERE session_id = 'mv' AND kind = 'message' ORDER BY seq")[0][0]
    _raw(db, "INSERT INTO reactions (message_id, session_id, author, emoji, at) VALUES (?, 'mv', 'u', 'x', 0)",
         (message,))
    _raw(db, "INSERT INTO reaction_takes (reaction_id, taken_at) SELECT id, 1 FROM reactions")
    target = _store(tmp_path / "target")
    _seed(target, "other")
    _raw(target, "INSERT INTO reactions (message_id, session_id, author, at) "
                 "SELECT id, 'other', 'u', 0 FROM messages WHERE session_id = 'other' AND kind = 'message'")
    assert _repair(target).import_moved_session(_repair(db).export_session_for_move("mv"), profile_name="work") \
        == "imported"
    assert _raw(target, "SELECT r.emoji, t.taken_at FROM reactions r JOIN reaction_takes t ON t.reaction_id = r.id "
                        "WHERE r.session_id = 'mv'") == [("x", 1.0)]
    assert _raw(target, "PRAGMA foreign_key_check") == []


# ------------------------------------------------------------------ read-only integrity rows on every SQLite (P1 floor)

def _refused(table: str) -> str:
    return f"unable to validate the inverted index for FTS5 table {table}: attempt to write a readonly database"


class _ScriptedCheck:
    """A connection whose integrity pragma answers its first ``limit`` scripted rows, recording every statement."""

    def __init__(self, rows: list[str], virtual: int) -> None:
        self.rows, self.virtual, self.sql, self.in_transaction = rows, virtual, [], False

    def execute(self, sql: str) -> Iterator[tuple]:
        self.sql.append(sql)
        if sql in ("BEGIN", "COMMIT"):
            self.in_transaction = sql == "BEGIN"
            return iter(())
        if sql == "PRAGMA table_list":
            return iter([("main", f"v{i}", "virtual", 1, 0, 0) for i in range(self.virtual)])
        assert self.in_transaction, f"{sql} ran outside the check's one read transaction"
        limit = int(sql[sql.index("(") + 1:-1])
        return iter([(row,) for row in self.rows[:limit]])


def test_a_complaint_behind_unverifiable_fts5_rows_is_kept_and_read_in_one_snapshot(monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.admin import _integrity

    monkeypatch.setattr(_integrity, "fts5_check_writes", lambda: True)
    conn = _ScriptedCheck([_refused("main.search_msg"), _refused('main.message search'), "rtree damaged"], virtual=3)
    assert _integrity.check(conn, limit=1) == ["rtree damaged"]
    assert conn.sql[0] == "BEGIN" and conn.sql[-1] == "COMMIT" and conn.sql.count("BEGIN") == 1
    conn = _ScriptedCheck([_refused("main.search_msg"), _refused("main.search_trigram")], virtual=2)
    assert _integrity.check(conn, limit=1) == ["ok"]


@pytest.mark.parametrize("probe", ["checks read-only", "cannot run"])
def test_unverifiable_fts5_rows_stand_unless_the_library_is_shown_to_check_by_writing(monkeypatch: pytest.MonkeyPatch,
                                                                                    probe: str):
    from persistence.sqlite_v2.admin import _integrity

    def cannot_run() -> bool:
        raise OSError("no space left on device")

    monkeypatch.setattr(_integrity, "fts5_check_writes", (lambda: False) if probe == "checks read-only" else cannot_run)
    rows = ["*** in database main ***\nTree 4 page 4: btreeInitPage() returns error code 11", _refused("main.t")]
    assert _integrity.check(_ScriptedCheck(rows, virtual=1)) == rows
    assert _integrity.check(_ScriptedCheck([_refused("main.t")], virtual=1), limit=1) == [_refused("main.t")]


def test_the_fts5_probe_matches_this_library_and_leaves_a_caller_transaction_alone(tmp_path: Path):
    from persistence.sqlite_v2.admin import _integrity

    path = tmp_path / "f.db"
    with closing(sqlite3.connect(str(path))) as conn:
        conn.execute('CREATE VIRTUAL TABLE "message search" USING fts5(body)')
        conn.execute("INSERT INTO \"message search\"(body) VALUES ('sound')")
        conn.commit()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, isolation_level=None)) as conn:
        raw = [row[0] for row in conn.execute("PRAGMA quick_check")]
        assert _integrity.fts5_check_writes() is (raw != ["ok"])
        assert raw == ["ok"] or raw == [_refused("main.message search")]
        conn.execute("BEGIN")
        assert _integrity.check(conn) == ["ok"] and conn.in_transaction
        conn.execute("COMMIT")
        assert _integrity.check(conn) == ["ok"] and not conn.in_transaction
