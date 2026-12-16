"""Protect damaged preimages without withholding healthy cron siblings."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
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


def migrate(root, *names):
    registry = Registry(
        plan.PLANS,
        plan.PASSES,
        {name: PASSES[name].BINDING for name in names},
        tuple(v for name in names for v in PASSES[name].VARIANTS),
    )
    install = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        install,
        [Migration("1.0.1", "1.0.2", registry.steps("1.0.2"))],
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


@pytest.mark.parametrize("lane", ["deliveries", "notepad"])
def test_unreadable_store_is_not_mislabeled_as_corruption(tmp_path, lane):
    store = tmp_path / f"cron/{lane}.db"
    store.parent.mkdir()
    store.touch()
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
