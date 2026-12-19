import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import deliveries_open_memory, plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.deliveries_open import BINDING, VARIANTS
from hermes_upgrade.passes.deliveries_open_memory import KEY, TARGETS
from hermes_upgrade.passes.machine import Machine

PASS = "deliveries-open"


@dataclass(frozen=True)
class QueueCells(harness.Owned):
    home_id: str = "root"

    def includes(self, d, column=""):
        return d.home == self.home_id and super().includes(d, column)


def apply(root: Path, before: str, after: str, *, expected_owed=()):
    machine = replace(Machine.current(), sqlite_version=(3, 54, 1), managed_file=lambda _: None)
    binding = replace(BINDING, machine=machine)
    registry = Registry(plan.PLANS, plan.PASSES, {PASS: binding}, VARIANTS)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after))],
        reporter=reporter,
        evidence=detect(installation),
    )
    assert tuple((o.kind, o.message) for o in result.owed) == expected_owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def test_known_difference_unknown_config_withholds_chmod(tmp_path, monkeypatch):
    monkeypatch.setattr(deliveries_open_memory, "start_established", lambda _: True)
    # v1.0.2:cron/delivery_queue.py:145-150 chmods unconditionally after initialization.
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o644)
    (tmp_path / "config.yaml").write_text("null\n")
    owed = (("unknown", "deliveries-open: file-mode tightening not decided; configuration unavailable"),)
    assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=owed) == [False]
    assert path.stat().st_mode & 0o777 == 0o644
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert db.execute("SELECT count(*) FROM deliveries").fetchone() == (0,)


def test_delivery_prefix_survives_tombstone_rename_failure(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    apply(tmp_path, "0.21.2", "0.21.3")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("ALTER TABLE deliveries DROP COLUMN for_failure")
        db.execute(
            "INSERT INTO deliveries(execution_id,job_json,content,status,created_at) "
            "VALUES('keep','{}','text','pending','past')"
        )
        db.execute("CREATE TABLE delivery_tombstones_old(local TEXT)")
    oracle = tmp_path / "oracle.db"
    oracle.write_bytes(path.read_bytes())
    # v1.0.2:cron/delivery_queue.py:94-107 releases each savepoint separately.
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        tagged_widen(db, "deliveries")
        with pytest.raises(sqlite3.OperationalError, match="already another table or index"):
            tagged_widen(db, "delivery_tombstones")
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not widen delivery_tombstones"),)
    assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=owed) == [False]
    assert dump(path) == dump(oracle)
    saved = image(path)
    apply(tmp_path, "1.0.1", "1.0.2", expected_owed=owed)
    assert image(path) == saved


def tagged_widen(db, table):
    (ddl,) = db.execute("SELECT sql FROM sqlite_schema WHERE type='table' AND name=?", (table,)).fetchone()
    db.execute("SAVEPOINT notification_disposition")
    try:
        db.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
        db.execute(ddl.replace("'unknown'", "'unknown','suppressed'"))
        db.execute(f"INSERT INTO {table} SELECT * FROM {table}_old")
        db.execute(f"DROP TABLE {table}_old")
        db.execute("RELEASE notification_disposition")
    except sqlite3.Error:
        db.execute("ROLLBACK TO notification_disposition")
        db.execute("RELEASE notification_disposition")
        raise


def dump(path):
    with closing(sqlite3.connect(path)) as db:
        return list(db.iterdump())


def image(path):
    st = path.stat()
    return path.read_bytes(), st.st_ino, st.st_mode, st.st_mtime_ns


@pytest.mark.parametrize("before,after", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4"), ("1.0.1", "1.0.2")])
def test_absent_optional(tmp_path, before, after):
    assert apply(tmp_path, before, after) == [True]
    assert not (tmp_path / "cron").exists()


@pytest.mark.parametrize(
    "lineage,before,after",
    [p for t in TARGETS for p in harness.pass_pairs(PASS, t)],
)
def test_golden(tmp_path, lineage, before, after):
    root = harness.stage(lineage, before, tmp_path)
    skipped = apply(root, before, after)
    source, target = (harness.expected(lineage, release) for release in (before, after))
    owned = []
    for path in source.keys() & target.keys():
        if not (path == KEY or (path.startswith("profiles/") and path.endswith("/" + KEY))):
            continue
        old, new = source[path], target[path]
        if "sqlite_master" not in old or "sqlite_master" not in new:
            continue
        declarations = [{row["name"]: row for row in item["sqlite_master"]} for item in (old, new)]
        objects = [
            name
            for name in (
                "deliveries",
                "delivery_tombstones",
                "sqlite_autoindex_deliveries_1",
                "sqlite_autoindex_delivery_tombstones_1",
            )
            if declarations[0].get(name) != declarations[1].get(name)
        ]
        home_id = "root" if path == KEY else f"profile:{path.split('/')[1]}"
        owned.append(QueueCells(KEY, objects=objects, home_id=home_id))
    assert all(skipped) == (not any(item.objects for item in owned))
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(
        root, lineage, before, owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )
    stores = list(root.rglob("deliveries.db"))
    images = [image(p) for p in stores]
    assert all(apply(root, before, after))
    assert images == [image(p) for p in stores]


def test_widens_both_preserving_rows(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o640)
    assert apply(tmp_path, "0.21.2", "0.21.3") == [False]
    assert path.stat().st_mode & 0o777 == 0o640
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(
            "INSERT INTO deliveries(execution_id,job_json,content,status,created_at) "
            "VALUES ('x','{}','saved','delivering','past')"
        )
        db.execute("INSERT INTO delivery_tombstones VALUES ('z','unknown',NULL)")
    apply(tmp_path, "0.21.3", "0.21.4")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert db.execute("SELECT status,content,for_failure FROM deliveries").fetchall() == [
            ("delivering", "saved", 0)
        ]
        assert db.execute("SELECT * FROM delivery_tombstones").fetchall() == [("z", "unknown", None)]
        db.execute("UPDATE deliveries SET status='suppressed'")
        db.execute("UPDATE delivery_tombstones SET terminal_status='suppressed'")


@pytest.mark.parametrize("table", ["deliveries", "delivery_tombstones"])
def test_authorized_same_text_rebuild_repeats_once_per_open(tmp_path, table):
    db_path = tmp_path / KEY
    db_path.parent.mkdir()
    db_path.touch()
    apply(tmp_path, "0.21.2", "0.21.3")
    with closing(sqlite3.connect(db_path, autocommit=True)) as db:
        ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name=?", (table,)).fetchone()[0]
        db.execute(f"DROP TABLE {table}")
        db.execute(ddl.replace("'unknown'", '"unknown"'))
    for _ in range(2):
        with closing(sqlite3.connect(db_path, autocommit=True)) as db:
            db.execute(f"CREATE TRIGGER attached AFTER INSERT ON {table} BEGIN SELECT 1; END")
        assert apply(tmp_path, "0.21.3", "0.21.4") == [False]
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("SELECT sql FROM sqlite_schema WHERE name=?", (table,)).fetchone() == (
                ddl.replace("'unknown'", '"unknown"'),
            )
            assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='attached'").fetchone()


def test_authorized_rebuild_replaces_all_literal_matches():
    from hermes_upgrade.passes.deliveries_open_memory import widen

    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("CREATE TABLE deliveries(a TEXT CHECK(a IN ('unknown')), b TEXT CHECK(b IN ('unknown')))")
        widen(db, "deliveries")
        db.execute("INSERT INTO deliveries VALUES ('suppressed','suppressed')")


def test_queue_notadb_is_member_damage(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.write_bytes(b"not a SQLite store")
    with closing(sqlite3.connect(path)) as db, pytest.raises(sqlite3.DatabaseError, match="not a database"):
        db.execute("CREATE TABLE IF NOT EXISTS deliveries(execution_id)")
    before = image(path)
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not read the queue schema"),)
    assert apply(tmp_path, "0.21.0", "0.21.1", expected_owed=owed) == [False]
    assert image(path) == before


def test_queue_index_name_collision_is_member_damage(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE retained(id TEXT)")
        db.execute("CREATE INDEX deliveries ON retained(id)")
        with pytest.raises(sqlite3.OperationalError, match="already an index"):
            db.execute("CREATE TABLE IF NOT EXISTS deliveries(execution_id TEXT PRIMARY KEY)")
    before = image(path)
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not declare the queue schema"),)
    assert apply(tmp_path, "0.21.0", "0.21.1", expected_owed=owed) == [False]
    assert image(path) == before


def test_queue_stage_failure_is_fatal_with_cause(tmp_path, monkeypatch):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    before = image(path)
    cause = OSError("private stage failed")

    def fail_stage(*_):
        raise cause

    monkeypatch.setattr(View, "store", fail_stage)
    with pytest.raises(MigrationRolledBackError) as error:
        apply(tmp_path, "0.21.0", "0.21.1")
    assert error.value.__cause__ is cause
    assert image(path) == before


@pytest.mark.parametrize("table", ["deliveries", "delivery_tombstones"])
def test_rebuild_check_failure_does_not_drop_valid_old_row(tmp_path, table):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE deliveries(id, status CHECK(status IN ('unknown')))")
        db.execute("CREATE TABLE delivery_tombstones(id, status CHECK(status IN ('unknown')))")
        db.execute(f"DROP TABLE {table}")
        db.execute(f"CREATE TABLE {table}(id, status CHECK(status NOT IN ('unknown')))")
        db.execute(f"INSERT INTO {table} VALUES (1,'suppressed')")
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    oracle = tmp_path / "oracle.db"
    oracle.write_bytes(path.read_bytes())
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        if table != "deliveries":
            tagged_widen(db, "deliveries")
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            tagged_widen(db, table)
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not widen {table}"),)
    apply(tmp_path, "0.21.3", "0.21.4", expected_owed=owed)
    assert dump(path) == dump(oracle)


@pytest.mark.parametrize("rollback", [False, True])
def test_tagged_reopen_changes_image_even_without_widened_declaration(tmp_path, rollback):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        check = "NOT IN ('unknown')" if rollback else 'IN ("unknown")'
        db.execute(f"CREATE TABLE deliveries(id, for_failure, status CHECK(status {check}))")
        db.execute("INSERT INTO deliveries VALUES (1,0,?)", ("suppressed" if rollback else "unknown",))
        db.execute("CREATE TABLE delivery_tombstones(status CHECK(status IN ('suppressed')))")
    oracle = tmp_path / "oracle.db"
    oracle.write_bytes(path.read_bytes())
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not widen deliveries"),) if rollback else ()
    prior = image(path)
    for _ in range(2):
        with closing(sqlite3.connect(oracle, autocommit=True)) as db:
            if rollback:
                with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                    tagged_widen(db, "deliveries")
            else:
                tagged_widen(db, "deliveries")
        apply(tmp_path, "0.21.3", "0.21.4", expected_owed=owed)
        actual = image(path)
        assert actual[0] != prior[0]
        assert actual[0] == oracle.read_bytes()
        prior = actual


@pytest.mark.parametrize("target", ["0.21.1", "0.21.2", "0.21.4"])
def test_create_empty_queue_matches_tag_sql(tmp_path, target):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    previous = {"0.21.1": "0.21.0", "0.21.2": "0.21.1", "0.21.4": "0.21.3"}
    apply(tmp_path, previous[target], target)
    with closing(sqlite3.connect(path)) as db:
        # Direct tagged CREATEs increment the cookie twice; a narrow CREATE followed by a
        # settling-loop rebuild would arrive at the right SQL but execute extra DDL.
        assert db.execute("PRAGMA schema_version").fetchone() == (2,)
        for table, field in (("deliveries", "job_json"), ("delivery_tombstones", "terminal_status")):
            (sql,) = db.execute("SELECT sql FROM sqlite_schema WHERE name=?", (table,)).fetchone()
            indent = 13 if target == "0.21.4" else 21
            assert f"\n{' ' * indent}{field} TEXT NOT NULL" in sql
            assert ("'unknown','suppressed'" in sql) == (target == "0.21.4")


@pytest.mark.parametrize("missing", ["for_failure", "delivery_tombstones"])
def test_first_queue_transaction_supplies_only_missing_declaration(tmp_path, missing):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(
            "CREATE TABLE deliveries(execution_id TEXT PRIMARY KEY, for_failure INTEGER NOT NULL DEFAULT 0)"
        )
        db.execute("CREATE TABLE delivery_tombstones(execution_id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO deliveries VALUES ('retained',0)")
        db.execute(
            "ALTER TABLE deliveries DROP COLUMN for_failure"
            if missing == "for_failure"
            else "DROP TABLE delivery_tombstones"
        )
    apply(tmp_path, "0.21.0", "0.21.1")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT execution_id,for_failure FROM deliveries").fetchall() == [("retained", 0)]
        assert db.execute("SELECT count(*) FROM delivery_tombstones").fetchone() == (0,)


def test_suppressed_identifier_is_not_tagged_literal(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(
            "CREATE TABLE deliveries(id, for_failure, suppressed_note, status CHECK(status IN ('unknown')))"
        )
        db.execute("INSERT INTO deliveries VALUES (1,0,'keep','unknown')")
    oracle = tmp_path / "oracle.db"
    oracle.write_bytes(path.read_bytes())
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        tagged_widen(db, "deliveries")
        expected = db.execute("SELECT sql FROM sqlite_schema WHERE name='deliveries'").fetchone()
    apply(tmp_path, "0.21.3", "0.21.4")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT sql FROM sqlite_schema WHERE name='deliveries'").fetchone() == expected
        assert db.execute("SELECT suppressed_note, status FROM deliveries").fetchall() == [
            ("keep", "unknown")
        ]


def test_deliveries_view_reports_tagged_alter_failure(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE VIEW deliveries AS SELECT 1 AS execution_id")
        db.execute("CREATE TABLE delivery_tombstones(execution_id TEXT PRIMARY KEY)")
        with pytest.raises(sqlite3.OperationalError, match="Cannot add a column to a view"):
            db.execute("ALTER TABLE deliveries ADD COLUMN for_failure INTEGER NOT NULL DEFAULT 0")
    before = image(path)
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not declare the queue schema"),)
    apply(tmp_path, "0.21.0", "0.21.1", expected_owed=owed)
    assert image(path) == before


VIEW_PAIRS = [("0.21.0", "0.21.1"), ("0.21.2", "0.21.3"), ("0.21.3", "0.21.4"), ("1.0.1", "1.0.2")]
VIEW_REPORT = (("damaged", f"deliveries-open: {KEY}: SQLite could not declare the queue schema"),)
ALTER = "ALTER TABLE deliveries ADD COLUMN for_failure INTEGER NOT NULL DEFAULT 0"
NARROW_TOMBSTONES = (
    "CREATE TABLE delivery_tombstones(execution_id TEXT PRIMARY KEY, terminal_status TEXT NOT NULL"
    " CHECK(terminal_status IN ('delivered','failed','unknown')), finished_at TEXT)"
)


def schema(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(
            "SELECT type,name,sql FROM sqlite_schema WHERE type IN ('table','view') ORDER BY name"
        ).fetchall()


@pytest.mark.parametrize("before,after", VIEW_PAIRS)
def test_broken_deliveries_view_keeps_tagged_tombstone_prefix(tmp_path, before, after):
    # v2026.9.7:cron/delivery_queue.py:97-124, v1.0.2:109-136: the deliveries CREATE IF NOT EXISTS
    # is satisfied by the view, the tombstone CREATE commits, then the ALTER raises on the view.
    view = "CREATE VIEW deliveries AS SELECT * FROM missing"
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(view)
    with closing(sqlite3.connect(":memory:", autocommit=True)) as oracle:
        oracle.execute(view)
        oracle.execute("CREATE TABLE IF NOT EXISTS deliveries(execution_id TEXT PRIMARY KEY)")
        with pytest.raises(sqlite3.OperationalError, match="Cannot add a column to a view"):
            oracle.execute(ALTER)
    for _ in range(2):
        assert apply(tmp_path, before, after, expected_owed=VIEW_REPORT) == [False]
        (kind, name, sql), tombstones = schema(path)
        assert (kind, name, sql) == ("view", "deliveries", view)
        assert tombstones[:2] == ("table", "delivery_tombstones")
        indent = 21 if after in ("0.21.1", "0.21.2") else 13
        assert f"\n{' ' * indent}terminal_status TEXT NOT NULL" in tombstones[2]
        assert ("'unknown','suppressed'" in tombstones[2]) == (after in ("0.21.4", "1.0.2"))


@pytest.mark.parametrize("before,after", VIEW_PAIRS)
def test_deliveries_view_exposing_failure_bit_still_reports_alter(tmp_path, before, after):
    # The tagged ALTER runs on every open regardless of the columns a view exposes.
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE VIEW deliveries AS SELECT 0 AS for_failure")
        db.execute(NARROW_TOMBSTONES)
    oracle = tmp_path / "oracle.db"
    oracle.write_bytes(path.read_bytes())
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        if after in ("0.21.4", "1.0.2"):
            tagged_widen(db, "delivery_tombstones")
        with pytest.raises(sqlite3.OperationalError, match="Cannot add a column to a view"):
            db.execute(ALTER)
    for _ in range(2):
        assert apply(tmp_path, before, after, expected_owed=VIEW_REPORT) == [False]
        assert dump(path) == dump(oracle)
        saved = image(path)
    assert apply(tmp_path, before, after, expected_owed=VIEW_REPORT) == [False]
    assert image(path) == saved


QUEUE_REFUSED = ("damaged", f"deliveries-open: {KEY}: stored permissions prevent opening for write")


def refuses_write(path):
    # The tagged queue opener runs its initializer on the actual path (v1.0.2:cron/delivery_queue.py:89-151).
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute("CREATE TABLE probe(x)")
    except sqlite3.OperationalError:
        return True
    return False


# J23 is retired (one rule for every store): an unwritable queue is left untouched and reported once.
@pytest.mark.parametrize("before,after", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4"), ("1.0.1", "1.0.2")])
@pytest.mark.parametrize("mode", [0o400, 0o444])
def test_unwritable_queue_is_left_untouched_and_reported_once(tmp_path, mode, before, after):
    assert not any(d.id == "J23" for variant in VARIANTS for d in variant.deviations)
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE deliveries(execution_id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO deliveries VALUES ('kept')")
    path.chmod(mode)
    if not refuses_write(path):
        pytest.skip("process can write a read-only file")
    original = image(path)
    for _ in range(2):  # Nothing was published, so a rerun reports the same store again.
        assert apply(tmp_path, before, after, expected_owed=(QUEUE_REFUSED,)) == [False]
        assert image(path) == original
        assert sorted(p.name for p in path.parent.iterdir()) == ["deliveries.db"]


def test_unwritable_queue_with_complete_declaration_is_not_reported(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    assert apply(tmp_path, "1.0.1", "1.0.2") == [False]
    path.chmod(0o400)
    original = image(path)
    assert apply(tmp_path, "1.0.1", "1.0.2") == [True]
    assert image(path) == original


def test_unwritable_damaged_queue_keeps_q07_report(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.write_bytes(b"not a SQLite store")
    path.chmod(0o400)
    original = image(path)
    owed = (("damaged", f"deliveries-open: {KEY}: SQLite could not read the queue schema"),)
    assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=owed) == [False]
    assert image(path) == original


@pytest.mark.skipif(os.name == "nt", reason="directory mode bits do not gate file creation on Windows")
def test_unwritable_cron_directory_keeps_queue_and_reports(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.parent.chmod(0o555)
    try:
        if not refuses_write(path):
            pytest.skip("process can write in a read-only directory")
        original = image(path)
        assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=(QUEUE_REFUSED,)) == [False]
        assert image(path) == original
    finally:
        path.parent.chmod(0o755)
