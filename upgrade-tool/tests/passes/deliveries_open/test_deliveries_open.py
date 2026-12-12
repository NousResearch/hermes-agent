import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import plan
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


def apply(root: Path, before: str, after: str, *, authorized=False, expected_owed=()):
    machine = replace(Machine.current(), sqlite_version=(3, 54, 1), managed_file=lambda _: None)
    binding = replace(
        BINDING,
        machine=machine,
        admit=(lambda *args: args[-1].home.store_exists(KEY)) if authorized else BINDING.admit,
    )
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


def test_known_difference_unknown_config_withholds_chmod(tmp_path):
    # v1.0.2:cron/delivery_queue.py:145-150 chmods unconditionally after initialization.
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o644)
    (tmp_path / "config.yaml").write_text("null\n")
    owed = (("unknown", "deliveries-open: file-mode tightening not decided; configuration unavailable"),)
    assert apply(tmp_path, "1.0.1", "1.0.2", authorized=True, expected_owed=owed) == [False]
    assert path.stat().st_mode & 0o777 == 0o644
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert db.execute("SELECT count(*) FROM deliveries").fetchone() == (0,)


@pytest.mark.xfail(
    strict=True,
    raises=MigrationRolledBackError,
    reason="before admission: keep the committed prefix as the tag does "
    "(v1.0.2:cron/delivery_queue.py:94-107)",
)
def test_authorized_delivery_prefix_survives_tombstone_rename_failure(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    apply(tmp_path, "0.21.2", "0.21.3", authorized=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(
            "INSERT INTO deliveries(execution_id,job_json,content,status,created_at) "
            "VALUES('keep','{}','text','pending','past')"
        )
        db.execute("CREATE TABLE delivery_tombstones_old(local TEXT)")
    before = path.read_bytes(), path.stat().st_ino
    assert apply(tmp_path, "1.0.1", "1.0.2") == [True]
    assert (path.read_bytes(), path.stat().st_ino) == before
    # Each tagged SAVEPOINT is released independently: only the second rename fails.
    try:
        apply(tmp_path, "1.0.1", "1.0.2", authorized=True)
    except MigrationRolledBackError as exc:
        assert "delivery_tombstones_old" in str(exc)
        assert (path.read_bytes(), path.stat().st_ino) == before
        raise
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT execution_id,status FROM deliveries").fetchall() == [("keep", "pending")]
        ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name='deliveries'").fetchone()[0]
        assert "'suppressed'" in ddl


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
    assert all(apply(root, before, after))
    harness.assert_rest_untouched(
        root, lineage, before, owned=[harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )
    apply(root, before, after, authorized=True)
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
        mode = old.get("mode") != new.get("mode") and new.get("mode") == "0o600"
        pragmas = ["journal_mode"] if old["pragmas"]["journal_mode"] != new["pragmas"]["journal_mode"] else []
        home_id = "root" if path == KEY else f"profile:{path.split('/')[1]}"
        owned.append(QueueCells(KEY, objects=objects, pragmas=pragmas, metadata=mode, home_id=home_id))
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(
        root, lineage, before, owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )
    stores = list(root.rglob("deliveries.db"))
    images = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in stores]
    assert all(apply(root, before, after, authorized=True))
    assert images == [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in stores]


def test_widens_both_preserving_rows(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    assert apply(tmp_path, "0.21.2", "0.21.3") == [True]
    assert path.read_bytes() == b""
    apply(tmp_path, "0.21.2", "0.21.3", authorized=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(
            "INSERT INTO deliveries(execution_id,job_json,content,status,created_at) "
            "VALUES ('x','{}','saved','delivering','past')"
        )
        db.execute("INSERT INTO delivery_tombstones VALUES ('z','unknown',NULL)")
    apply(tmp_path, "0.21.3", "0.21.4", authorized=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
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
    apply(tmp_path, "0.21.2", "0.21.3", authorized=True)
    with closing(sqlite3.connect(db_path, autocommit=True)) as db:
        ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name=?", (table,)).fetchone()[0]
        db.execute(f"DROP TABLE {table}")
        db.execute(ddl.replace("'unknown'", '"unknown"'))
    for _ in range(2):
        with closing(sqlite3.connect(db_path, autocommit=True)) as db:
            db.execute(f"CREATE TRIGGER attached AFTER INSERT ON {table} BEGIN SELECT 1; END")
        assert apply(tmp_path, "0.21.3", "0.21.4", authorized=True) == [False]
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
