"""Protect damaged preimages without withholding healthy cron siblings."""

import errno
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import home
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, evaluate_notices, recover, run
from hermes_upgrade.lib import fsx
from hermes_upgrade.passes import deliveries_open, executions_open, mail_drain, notepad_open, plan
from hermes_upgrade.passes.api import Registry

PASSES = {
    name.replace("_", "-"): module
    for name, module in (
        ("deliveries_open", deliveries_open),
        ("executions_open", executions_open),
        ("notepad_open", notepad_open),
        ("mail_drain", mail_drain),
    )
}


def migrate(root, *names, notices=False, evidence=None):
    # notices=True registers the shipped mail notice callbacks exactly as the release registry does.
    registry = Registry(
        plan.PLANS,
        plan.PASSES,
        {name: PASSES[name].BINDING for name in names},
        tuple(v for name in names for v in PASSES[name].VARIANTS),
        notice_rows=plan.NOTICES if notices else None,
        notice_predicates=mail_drain.NOTICES if notices else None,
    )
    if notices:
        assert {n.id for n in registry.notices("1.0.2")} >= {"cron-missing-outcome"}
    install = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        install,
        [Migration("1.0.1", "1.0.2", registry.steps("1.0.2"), notices=registry.notices("1.0.2"))],
        reporter=reporter,
        evidence=evidence or detect(install),
    )
    return [(entry.kind, entry.message) for entry in result.owed]


def image(path):
    st = path.stat()
    return path.read_bytes(), st.st_ino, st.st_mode, st.st_mtime_ns


@pytest.mark.parametrize(
    ("lane", "table"),
    [
        ("deliveries", "deliveries"),
        ("deliveries", "delivery_tombstones"),
        ("notepad", "other"),
        ("executions", "other"),
    ],
)
def test_corrupt_page_is_not_staged_and_healthy_sibling_publishes(tmp_path, monkeypatch, lane, table):
    key = f"cron/{lane}.db"
    store = tmp_path / key
    store.parent.mkdir()
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute(f"CREATE TABLE {table}(id INTEGER PRIMARY KEY)")
        db.execute(f"INSERT INTO {table} VALUES (1)")
        (page,) = db.execute("SELECT rootpage FROM sqlite_schema WHERE name=?", (table,)).fetchone()
        (size,) = db.execute("PRAGMA page_size").fetchone()
    with store.open("r+b") as out:
        out.seek((page - 1) * size)
        out.write(b"\xff" * 64)
    kind = "deliveries" if lane == "notepad" else "notepad"
    sibling = tmp_path / f"cron/{kind}.db"
    sibling.touch()
    before = image(store)
    original_store = View.store
    staged = []

    def observed(view, rel):
        staged.append(rel)
        return original_store(view, rel)

    monkeypatch.setattr(View, "store", observed)
    assert migrate(tmp_path, f"{lane}-open", f"{kind}-open") == [
        ("damaged", f"{lane}-open: {key}: SQLite integrity check failed"),
    ]
    assert key not in staged
    assert image(store) == before
    with closing(sqlite3.connect(sibling)) as db:
        expected = "cron_notepad" if kind == "notepad" else "deliveries"
        assert db.execute("SELECT name FROM sqlite_schema WHERE name=?", (expected,)).fetchone() == (
            expected,
        )


@pytest.mark.parametrize("pending", [True, False])
def test_index_damage_requires_full_check_only_when_pending(tmp_path, pending):
    store = tmp_path / "cron/notepad.db"
    store.parent.mkdir()
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute("CREATE TABLE other(id)")
        db.execute("CREATE INDEX local_idx ON other(id)")
        db.execute("INSERT INTO other VALUES (1),(1)")
        db.execute("PRAGMA writable_schema=ON")
        db.execute(
            "UPDATE sqlite_schema SET sql='CREATE UNIQUE INDEX local_idx ON other(id)' WHERE name='local_idx'"
        )
        if not pending:
            db.execute("CREATE TABLE cron_notepad(job_id,key,value,updated_at)")
    with closing(sqlite3.connect(store)) as db:
        assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
    before = image(store)
    expected = (
        [("damaged", "notepad-open: cron/notepad.db: SQLite integrity check failed")] if pending else []
    )
    assert migrate(tmp_path, "notepad-open") == expected
    assert image(store) == before


def test_mail_never_stages_a_store_even_when_queue_is_damaged(tmp_path, monkeypatch):
    cron = tmp_path / "cron"
    pending = cron / "bot_chat_pending"
    pending.mkdir(parents=True)
    envelope = pending / "record.json"
    envelope.write_text('{"sequence":1,"status":"queued"}', encoding="utf-8")
    queue = cron / "deliveries.db"
    queue.write_bytes(b"not a database")
    before = image(queue), image(envelope)

    def no_stage(*_):
        pytest.fail("mail-drain may not stage a store")

    monkeypatch.setattr(View, "store", no_stage)
    assert migrate(tmp_path, "mail-drain") == []
    assert (image(queue), image(envelope)) == before


@pytest.mark.parametrize(
    ("lane", "name"), [("deliveries", "delivery_tombstones"), ("notepad", "cron_notepad")]
)
def test_same_named_view_is_a_silent_create_noop(tmp_path, lane, name):
    store = tmp_path / f"cron/{lane}.db"
    store.parent.mkdir()
    ddl = f"CREATE TABLE IF NOT EXISTS {name}(id)"
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute(f"CREATE VIEW {name} AS SELECT 1 AS id")
        db.execute(ddl)
    for _ in range(2):
        assert migrate(tmp_path, f"{lane}-open") == []
        before = image(store)
        assert migrate(tmp_path, f"{lane}-open") == []
        assert image(store) == before
    with closing(sqlite3.connect(store)) as db:
        assert db.execute("SELECT type FROM sqlite_schema WHERE name=?", (name,)).fetchone() == ("view",)


def test_failed_savepoint_release_cannot_leave_transaction_open(tmp_path, monkeypatch):
    store = tmp_path / "cron/deliveries.db"
    store.parent.mkdir()
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute("CREATE TABLE deliveries(id, status CHECK(status IN ('unknown')))")
        db.execute("CREATE TABLE deliveries_old(id)")
    sibling = tmp_path / "cron/notepad.db"
    sibling.touch()
    original = View.store
    before = image(store)
    trace = []

    def deny_release(view, rel):
        db = original(view, rel)
        if rel == "cron/deliveries.db":
            db.set_trace_callback(trace.append)
            db.set_authorizer(
                lambda action, arg, *_: (
                    sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_SAVEPOINT and arg == "RELEASE"
                    else sqlite3.SQLITE_OK
                )
            )
        return db

    monkeypatch.setattr(View, "store", deny_release)
    # Authorizer failure is machinery, but it must still end the transaction before classification.
    with pytest.raises(MigrationRolledBackError) as failure:
        migrate(tmp_path, "deliveries-open", "notepad-open")
    assert failure.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_AUTH
    assert "ROLLBACK" in trace
    assert image(store) == before


@pytest.mark.parametrize("leftover", [False, True], ids=["alone", "shm-leftover"])
@pytest.mark.parametrize("lane", ["deliveries", "executions", "notepad"])
def test_unreadable_store_is_not_mislabeled_as_corruption(tmp_path, lane, leftover):
    store = tmp_path / f"cron/{lane}.db"
    store.parent.mkdir()
    store.touch()
    kind = "deliveries" if lane == "notepad" else "notepad"
    sibling = tmp_path / f"cron/{kind}.db"
    sibling.touch()
    if leftover:  # deciding whether SQLite uses it must not replace the opener's own error
        Path(f"{store}-shm").touch()
    before = image(store)
    store.chmod(0)
    try:
        try:
            with closing(sqlite3.connect(store.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        except sqlite3.OperationalError as oracle:
            assert oracle.sqlite_errorcode in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_READONLY)
        else:
            pytest.skip("process can read a mode-000 file")
        # Rule 10a: one report by path, without a word about damage; the healthy sibling upgrades.
        assert migrate(tmp_path, f"{lane}-open", f"{kind}-open") == [
            ("damaged", f"{lane}-open: cron/{lane}.db: stored permissions prevent opening"),
        ]
        assert store.stat().st_mode & 0o777 == 0
    finally:
        store.chmod(before[2] & 0o777)
    assert image(store) == before
    assert declared(sibling)


def declared(store):
    with closing(sqlite3.connect(store)) as db:
        return bool(db.execute("SELECT 1 FROM sqlite_schema WHERE type='table'").fetchall())


LANES = ["deliveries", "executions", "notepad"]


def lane_pair(root, lane):
    kind = "deliveries" if lane == "notepad" else "notepad"
    store, sibling = root / f"cron/{lane}.db", root / f"cron/{kind}.db"
    store.parent.mkdir()
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute("CREATE TABLE kept(x)")
    sibling.touch()
    return store, sibling, (f"{lane}-open", f"{kind}-open")


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO, errno.ELOOP], ids=errno.errorcode.get)
@pytest.mark.parametrize("where", ["lstat", "read"])
@pytest.mark.parametrize("lane", LANES)
def test_failed_look_at_a_cron_store_is_its_one_report(tmp_path, monkeypatch, lane, where, code):
    store, sibling, names = lane_pair(tmp_path, lane)
    before, hits = image(store), []
    original = Path.lstat if where == "lstat" else home.reader

    def look(path, *args, **kwargs):
        if path == store:
            hits.append(True)
            raise OSError(code, os.strerror(code), str(path))
        return original(path, *args, **kwargs)

    install = discover(tmp_path)
    evidence = detect(install)
    with monkeypatch.context() as patched:
        patched.setattr(*((Path, "lstat", look) if where == "lstat" else (home, "reader", look)))
        owed = migrate(tmp_path, *names, evidence=evidence)
    text = "stored files could not be inspected" if where == "lstat" else "stored file could not be read"
    assert hits and owed == [("damaged", f"{lane}-open: cron/{lane}.db: {text}")]
    assert image(store) == before and declared(sibling)


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EMFILE], ids=errno.errorcode.get)
@pytest.mark.parametrize("lane", LANES)
def test_failure_of_the_tools_own_reader_is_not_the_stores(tmp_path, monkeypatch, lane, code):
    store, sibling, names = lane_pair(tmp_path, lane)
    before = image(store), image(sibling)
    evidence = detect(discover(tmp_path))
    original = home.reader

    def full(path, *args, **kwargs):
        if path == store:
            raise OSError(code, os.strerror(code))
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patched, pytest.raises(MigrationRolledBackError) as failure:
        patched.setattr(home, "reader", full)
        migrate(tmp_path, *names, evidence=evidence)
    assert failure.value.__cause__.errno == code and (image(store), image(sibling)) == before


def wal_family(store, *, ledger=True):
    """Leave committed content in a -wal beside the store, as an unclean close does."""
    live = store.with_name("live.db")
    with closing(sqlite3.connect(live, autocommit=True)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("CREATE TABLE kept(x)")
        if ledger:
            db.execute("CREATE TABLE executions(id TEXT PRIMARY KEY, delivery_outcome TEXT)")
        for suffix in ("", "-wal"):
            Path(f"{store}{suffix}").write_bytes(Path(f"{live}{suffix}").read_bytes())
    live.unlink()
    assert Path(f"{store}-wal").stat().st_size


def fail_sqlite(patched, store):
    """SQLite's I/O error at the first open of the store's private copy (or of the original)."""
    connect, content, hits = sqlite3.connect, store.read_bytes(), []

    def fail(db, *args, **kwargs):
        text = os.fspath(db)
        private = "hermes-upgrade-probe-" in text and Path(text).is_file()
        if text.startswith(store.as_uri()) or (private and Path(text).read_bytes() == content):
            hits.append(text)
            exc = sqlite3.OperationalError("disk I/O error")
            exc.sqlite_errorcode = sqlite3.SQLITE_IOERR
            raise exc
        return connect(db, *args, **kwargs)

    patched.setattr(sqlite3, "connect", fail)
    return hits


def fail_reads(patched, path):
    """A bad sector: the entry and its header can be looked at, the copy cannot be made."""
    original = fsx._read_block

    def fail(stream, src):
        if src == path:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return original(stream, src)

    patched.setattr(fsx, "_read_block", fail)


@pytest.mark.parametrize("wal", [False, True], ids=["clean", "wal"])
@pytest.mark.parametrize("lane", LANES)
def test_sqlite_error_is_the_stores_only_when_the_original_cannot_be_read(tmp_path, monkeypatch, lane, wal):
    # EM-06-CRON-PRIVATE-IO: SQLite only opens the tool's copy, so its error is never the original's.
    store, sibling, names = lane_pair(tmp_path, lane)
    if wal:
        wal_family(store)
    family = [store, *([Path(f"{store}-wal")] if wal else [])]
    before, other = [image(p) for p in family], image(sibling)
    evidence = detect(discover(tmp_path))
    with monkeypatch.context() as patched, pytest.raises(MigrationRolledBackError) as failure:
        hits = fail_sqlite(patched, store)
        migrate(tmp_path, *names, evidence=evidence)
    assert hits and failure.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_IOERR
    assert [image(p) for p in family] == before and image(sibling) == other
    for unreadable in family:
        sibling.write_bytes(b"")
        with monkeypatch.context() as patched:
            fail_sqlite(patched, store)
            fail_reads(patched, unreadable)
            owed = migrate(tmp_path, *names, evidence=evidence)
        assert owed == [("damaged", f"{lane}-open: cron/{lane}.db: stored file could not be read")]
        assert [image(p) for p in family] == before and declared(sibling)


@pytest.mark.parametrize("lane", LANES)
def test_failed_write_of_the_private_copy_is_not_the_stores(tmp_path, monkeypatch, lane):
    store, sibling, names = lane_pair(tmp_path, lane)
    wal_family(store)
    before, original = (image(store), image(sibling)), home.copy_file
    evidence = detect(discover(tmp_path))

    def fail(src, dst, **kwargs):
        if src == store:
            raise OSError(errno.EIO, "copy could not be flushed")  # as fsync: it names no file
        return original(src, dst, **kwargs)

    with monkeypatch.context() as patched, pytest.raises(MigrationRolledBackError) as failure:
        patched.setattr(home, "copy_file", fail)
        migrate(tmp_path, *names, evidence=evidence)
    assert failure.value.__cause__.errno == errno.EIO
    assert (image(store), image(sibling)) == before


def test_mail_notice_tells_the_tools_failure_from_an_unreadable_ledger(tmp_path, monkeypatch):
    envelope(tmp_path, "settled")
    ledger = tmp_path / "cron/executions.db"
    wal_family(ledger)
    before = image(ledger)
    evidence = detect(discover(tmp_path))
    with monkeypatch.context() as patched, pytest.raises(MigrationRolledBackError) as failure:
        hits = fail_sqlite(patched, ledger)
        migrate(tmp_path, "mail-drain", notices=True, evidence=evidence)
    assert hits and failure.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_IOERR
    with monkeypatch.context() as patched:
        fail_sqlite(patched, ledger)
        fail_reads(patched, ledger)
        assert migrate(tmp_path, "mail-drain", notices=True, evidence=evidence) == []
    assert image(ledger) == before


@pytest.mark.parametrize("lane", LANES)
def test_failed_staging_of_a_cron_store_is_fatal(tmp_path, monkeypatch, lane):
    store, sibling, names = lane_pair(tmp_path, lane)
    before, original = (image(store), image(sibling)), View.store

    def fail(view, rel):
        if rel == f"cron/{lane}.db":
            raise OSError(errno.EIO, "stage write failed")
        return original(view, rel)

    monkeypatch.setattr(View, "store", fail)
    with pytest.raises(MigrationRolledBackError, match="stage write failed"):
        migrate(tmp_path, *names)
    assert (image(store), image(sibling)) == before


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX modes")
def test_cron_directory_nobody_may_search_is_one_report_per_store(tmp_path):
    cron = tmp_path / "cron"
    for lane in LANES:
        cron.mkdir(exist_ok=True)
        (cron / f"{lane}.db").touch()
    before = [image(cron / f"{lane}.db") for lane in LANES]
    evidence = detect(discover(tmp_path))
    cron.chmod(0)
    try:
        if os.access(cron / "notepad.db", os.F_OK):
            pytest.skip("process can search a mode-000 directory")
        owed = migrate(tmp_path, *(f"{lane}-open" for lane in LANES), evidence=evidence)
    finally:
        cron.chmod(0o755)
    assert sorted(owed) == [
        ("damaged", f"{lane}-open: cron/{lane}.db: stored permissions prevent opening") for lane in LANES
    ]
    assert [image(cron / f"{lane}.db") for lane in LANES] == before


def corrupt_table_page(store, table):
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        (page,) = db.execute("SELECT rootpage FROM sqlite_schema WHERE name=?", (table,)).fetchone()
        (size,) = db.execute("PRAGMA page_size").fetchone()
    with store.open("r+b") as out:
        out.seek((page - 1) * size)
        out.write(b"\xff" * 64)


def envelope(root, status):
    path = root / "cron/bot_chat_pending/record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    job = {"id": "j", "execution_id": "e"}
    path.write_text(json.dumps({"id": "r", "status": status, "sequence": 1, "job": job}), encoding="utf-8")
    return path


@pytest.mark.parametrize("status", ["queued", "settled"])
@pytest.mark.parametrize("damage", ["notadb", "corrupt-page"])
def test_registered_mail_notice_leaves_damaged_ledger_to_its_member(tmp_path, damage, status):
    # A settled record with an execution ID is a J16 candidate: the notice must reach the ledger.
    mail = envelope(tmp_path, status)
    ledger = tmp_path / "cron/executions.db"
    if damage == "notadb":
        ledger.write_bytes(b"Not a database. Only fixture text.")
        report = "SQLite could not read the execution schema"
    else:
        with closing(sqlite3.connect(ledger, autocommit=True)) as db:
            db.execute("CREATE TABLE executions(id TEXT PRIMARY KEY, delivery_outcome TEXT)")
            db.execute("INSERT INTO executions VALUES ('e','queued')")
        corrupt_table_page(ledger, "executions")
        with closing(sqlite3.connect(ledger)) as db, pytest.raises(sqlite3.DatabaseError):
            db.execute("SELECT 1 FROM executions WHERE id='e' AND delivery_outcome='queued'").fetchone()
        report = "SQLite integrity check failed"
    notepad = tmp_path / "cron/notepad.db"
    notepad.touch()
    before = image(ledger), image(mail)
    owed = migrate(tmp_path, "executions-open", "notepad-open", "mail-drain", notices=True)
    assert owed == [("damaged", f"executions-open: cron/executions.db: {report}")]
    assert (image(ledger), image(mail)) == before
    with closing(sqlite3.connect(notepad)) as db:
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='cron_notepad'").fetchone() == ("table",)


@pytest.mark.parametrize("status", [[], {}, ["settled"], {"status": "settled"}], ids=repr)
@pytest.mark.parametrize("ledger_kind", ["absent", "no-outcome-column", "queued-outcome", "notadb"])
def test_registered_mail_notice_ignores_non_string_status(tmp_path, ledger_kind, status):
    # JSON lists and objects are valid envelope values but no terminal status: not a J16 candidate.
    mail = envelope(tmp_path, status)
    ledger = tmp_path / "cron/executions.db"
    names = ["notepad-open", "mail-drain"]
    expected = []
    if ledger_kind == "notadb":
        ledger.write_bytes(b"Not a database. Only fixture text.")
        names.insert(0, "executions-open")
        report = "executions-open: cron/executions.db: SQLite could not read the execution schema"
        expected = [("damaged", report)]
    elif ledger_kind != "absent":
        column = ", delivery_outcome TEXT" if ledger_kind == "queued-outcome" else ""
        with closing(sqlite3.connect(ledger, autocommit=True)) as db:
            db.execute(f"CREATE TABLE executions(id TEXT PRIMARY KEY{column})")
            row = "('e','queued')" if column else "('e')"
            db.execute(f"INSERT INTO executions VALUES {row}")
    notepad = tmp_path / "cron/notepad.db"
    notepad.touch()
    before = image(mail), image(ledger) if ledger.exists() else None
    assert migrate(tmp_path, *names, notices=True) == expected
    assert (image(mail), image(ledger) if ledger.exists() else None) == before
    with closing(sqlite3.connect(notepad)) as db:
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='cron_notepad'").fetchone() == ("table",)


def test_unwritable_notepad_is_reported_once_and_healthy_queue_publishes(tmp_path):
    # J23 is retired: the notepad stays as it is, its path is reported once, the queue still upgrades.
    notepad = tmp_path / "cron/notepad.db"
    notepad.parent.mkdir()
    notepad.touch()
    notepad.chmod(0o400)
    try:
        with closing(sqlite3.connect(notepad, autocommit=True)) as db:
            db.execute("CREATE TABLE probe(x)")
    except sqlite3.OperationalError:
        pass
    else:
        pytest.skip("process can write a read-only file")
    queue = tmp_path / "cron/deliveries.db"
    queue.touch()
    before = image(notepad)
    assert migrate(tmp_path, "deliveries-open", "notepad-open") == [
        ("damaged", "notepad-open: cron/notepad.db: stored permissions prevent opening for write"),
    ]
    assert image(notepad) == before
    with closing(sqlite3.connect(queue)) as db:
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='deliveries'").fetchone() == ("table",)


def refuses_write(path):
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute("CREATE TABLE probe(x)")
    except sqlite3.OperationalError:
        return True
    return False


@pytest.mark.parametrize("mode", [0o400, 0o444])
def test_unwritable_queue_and_ledger_are_reported_once_and_notepad_publishes(tmp_path, mode):
    # J23 is retired for every cron store: no private-copy upgrade, one failed-opener report per store.
    cron = tmp_path / "cron"
    cron.mkdir()
    queue, ledger, notepad = cron / "deliveries.db", cron / "executions.db", cron / "notepad.db"
    for path in (queue, ledger):
        path.touch()
        path.chmod(mode)
    notepad.touch()
    if not refuses_write(queue):
        pytest.skip("process can write a read-only file")
    before = image(queue), image(ledger)
    for _ in range(2):  # Nothing was published, so a rerun reports and leaves them again.
        assert sorted(migrate(tmp_path, "deliveries-open", "executions-open", "notepad-open")) == [
            ("damaged", "deliveries-open: cron/deliveries.db: stored permissions prevent opening for write"),
            ("damaged", "executions-open: cron/executions.db: stored permissions prevent opening for write"),
        ]
        assert (image(queue), image(ledger)) == before
        assert sorted(p.name for p in cron.iterdir()) == ["deliveries.db", "executions.db", "notepad.db"]
    with closing(sqlite3.connect(notepad)) as db:
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='cron_notepad'").fetchone() == ("table",)


def test_unwritable_stores_with_complete_declarations_are_not_reported(tmp_path):
    # A read-only store whose declarations are complete is never opened for write: no failed opener.
    cron = tmp_path / "cron"
    cron.mkdir()
    stores = [cron / name for name in ("deliveries.db", "executions.db", "notepad.db")]
    for path in stores:
        path.touch()
    names = ("deliveries-open", "executions-open", "notepad-open")
    assert migrate(tmp_path, *names) == []
    for path in stores:
        path.chmod(0o444)
    if not refuses_write(stores[0]):
        pytest.skip("process can write a read-only file")
    before = [image(path) for path in stores]
    assert migrate(tmp_path, *names) == []
    assert [image(path) for path in stores] == before


def test_mail_notice_does_not_open_ledger_without_terminal_candidate(tmp_path, monkeypatch):
    envelope(tmp_path, "queued")
    (tmp_path / "cron/executions.db").write_bytes(b"Not a database. Only fixture text.")
    original = View.store_reader

    def guarded(view, rel, **options):
        assert rel != "cron/executions.db", "J16 opened the ledger without a terminal record"
        return original(view, rel, **options)

    row = plan.NOTICES["cron-missing-outcome"]
    notice = mail_drain.NOTICES["cron-missing-outcome"].bind(
        "cron-missing-outcome", plan.PASSES["mail-drain"].scope, row[4], row[5]
    )
    install = discover(tmp_path)
    evidence = detect(install)  # version detection may read the ledger; the notice may not
    monkeypatch.setattr(View, "store_reader", guarded)
    migration = Migration("1.0.1", "1.0.2", (), notices=(notice,))
    assert not evaluate_notices(install, [migration], evidence=evidence)


def test_mail_notice_leaves_an_unreadable_ledger_to_its_member(tmp_path):
    envelope(tmp_path, "settled")
    ledger = tmp_path / "cron/executions.db"
    with closing(sqlite3.connect(ledger, autocommit=True)) as db:
        db.execute("CREATE TABLE executions(id TEXT PRIMARY KEY, delivery_outcome TEXT)")
    before = image(ledger)
    ledger.chmod(0)
    try:
        try:
            with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        except sqlite3.OperationalError:
            pass
        else:
            pytest.skip("process can read a mode-000 file")
        # Rule 10a: a notice's evidence that cannot be read is unknown; the ledger's own pass reports it.
        assert migrate(tmp_path, "executions-open", "mail-drain", notices=True) == [
            ("damaged", "executions-open: cron/executions.db: stored permissions prevent opening"),
        ]
    finally:
        ledger.chmod(before[2] & 0o777)
    assert image(ledger) == before


def test_broken_queue_view_keeps_tagged_prefix_and_healthy_sibling(tmp_path):
    # v1.0.2:cron/delivery_queue.py:109-136: CREATE IF NOT EXISTS leaves the view, the tombstone
    # CREATE commits, then the ALTER raises; only the queue member stops.
    view = "CREATE VIEW deliveries AS SELECT * FROM missing"
    queue = tmp_path / "cron/deliveries.db"
    queue.parent.mkdir()
    with closing(sqlite3.connect(queue, autocommit=True)) as db:
        db.execute(view)
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    notepad = tmp_path / "cron/notepad.db"
    notepad.touch()
    assert migrate(tmp_path, "deliveries-open", "notepad-open") == [
        ("damaged", "deliveries-open: cron/deliveries.db: SQLite could not declare the queue schema"),
    ]
    with closing(sqlite3.connect(queue)) as db:
        assert db.execute("SELECT type,name,sql FROM sqlite_schema ORDER BY name").fetchall()[0] == (
            "view",
            "deliveries",
            view,
        )
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='delivery_tombstones'").fetchone() == (
            "table",
        )
    with closing(sqlite3.connect(notepad)) as db:
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='cron_notepad'").fetchone() == ("table",)


def snapshot(root):
    result = {}
    for name in ("deliveries", "notepad"):
        with closing(sqlite3.connect(root / f"cron/{name}.db")) as db:
            result[name] = list(db.iterdump())
    return result


def eager_inputs(root):
    (root / "cron").mkdir(parents=True)
    with closing(sqlite3.connect(root / "cron/deliveries.db", autocommit=True)) as db:
        db.execute(
            "CREATE TABLE deliveries(execution_id TEXT PRIMARY KEY, status TEXT CHECK(status IN ('unknown')))"
        )
        db.execute("INSERT INTO deliveries VALUES ('kept','unknown')")
    with closing(sqlite3.connect(root / "cron/notepad.db", autocommit=True)) as db:
        db.execute("CREATE TABLE unrelated(a)")
        db.execute("INSERT INTO unrelated VALUES (5)")


@pytest.mark.parametrize("rollback", [False, True])
def test_eager_writers_recover_after_commit_intent(tmp_path, rollback):
    # ROUTINES.md crash rule: kill a real child after commit intent, then recover.
    reference, root = tmp_path / "reference", tmp_path / "crashed"
    for top in (reference, root):
        eager_inputs(top)
    before = snapshot(root)
    assert migrate(reference, "deliveries-open", "notepad-open") == []
    expected = snapshot(reference)
    assert expected != before
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from test_cron_store_integrity import migrate, Path;"
            " migrate(Path(sys.argv[1]), 'deliveries-open', 'notepad-open')",
            str(root),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    outcome = recover(discover(root), rollback=rollback, reporter=Mock(spec=Reporter))
    assert outcome and outcome.outcome == ("rolled-back" if rollback else "completed")
    assert snapshot(root) == (before if rollback else expected)
    assert migrate(root, "deliveries-open", "notepad-open") == []
    assert snapshot(root) == expected
