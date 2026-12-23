"""Protect damaged preimages without withholding healthy cron siblings."""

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
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, evaluate_notices, recover, run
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


def migrate(root, *names, notices=False):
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
        evidence=detect(install),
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
@pytest.mark.parametrize("lane", ["deliveries", "notepad"])
def test_unreadable_store_is_not_mislabeled_as_corruption(tmp_path, lane, leftover):
    store = tmp_path / f"cron/{lane}.db"
    store.parent.mkdir()
    store.touch()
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
        with pytest.raises(MigrationRolledBackError) as failure:
            migrate(tmp_path, f"{lane}-open")
        assert isinstance(failure.value.__cause__, sqlite3.OperationalError)
        assert store.stat().st_mode & 0o777 == 0
    finally:
        store.chmod(before[2] & 0o777)
    assert image(store) == before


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

    def guarded(view, rel):
        assert rel != "cron/executions.db", "J16 opened the ledger without a terminal record"
        return original(view, rel)

    row = plan.NOTICES["cron-missing-outcome"]
    notice = mail_drain.NOTICES["cron-missing-outcome"].bind(
        "cron-missing-outcome", plan.PASSES["mail-drain"].scope, row[4], row[5]
    )
    install = discover(tmp_path)
    evidence = detect(install)  # version detection may read the ledger; the notice may not
    monkeypatch.setattr(View, "store_reader", guarded)
    migration = Migration("1.0.1", "1.0.2", (), notices=(notice,))
    assert not evaluate_notices(install, [migration], evidence=evidence)


def test_mail_notice_keeps_unreadable_ledger_fatal(tmp_path):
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
        # Only diagnosed corruption is unavailable evidence; an I/O failure is not presumed damage.
        with pytest.raises(MigrationRolledBackError) as failure:
            migrate(tmp_path, "mail-drain", notices=True)
        assert isinstance(failure.value.__cause__, sqlite3.OperationalError)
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
