import sqlite3
from contextlib import closing

import harness
import pytest
from test_room_driver import NAMES, catalog, ddl_for, execute, sql

from hermes_upgrade import RELEASES

TABLES = {
    "room-driver": {"hosted_room_driver_leases", "hosted_room_driver_tasks"},
    "room-replica": {"hosted_room_replicas", "hosted_room_replica_events"},
}
PAIRS = [(n, *p) for n in NAMES for t in RELEASES[1:] for p in harness.pass_pairs(n, t)]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def apply_oracle(root, target, name):
    for path in [*root.rglob("state.db"), *root.rglob("shared-state.db")]:
        if not sql(path, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_rooms'"):
            continue
        for statement in ddl_for(target, name):
            sql(path, statement)


@pytest.mark.parametrize("name,lineage,source,target", PAIRS)
def test_golden(tmp_path, name, lineage, source, target):
    root = harness.stage(lineage, source, tmp_path / "actual")
    oracle = harness.stage(lineage, source, tmp_path / "oracle")
    apply_oracle(oracle, target, name)
    observed = harness.stage(lineage, target, tmp_path / "target")
    assert not execute(root, target, name).owed
    tables = TABLES[name]
    for path in [*root.rglob("state.db"), *root.rglob("shared-state.db")]:
        relative = path.relative_to(root)
        oracle_db = oracle / relative
        wanted = catalog(oracle_db, name)
        assert catalog(path, name) == wanted
        matched = observed / relative
        if not matched.is_file() or catalog(matched, name) != wanted:
            matched = oracle_db
        with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(matched)) as expected:
            for table in sorted(tables):
                if any(row[1] == table for row in wanted):
                    assert sorted(db.execute(f"SELECT * FROM {table}").fetchall(), key=repr) == sorted(
                        expected.execute(f"SELECT * FROM {table}").fetchall(), key=repr)
    objects = tables | {f"sqlite_autoindex_{table}_*" for table in tables}
    if name == "room-driver":
        objects.add("idx_hosted_room_driver_tasks_status")
    owned = [harness.Owned(key, tables=tables, objects=objects) for key in ("state.db", "shared-state.db")]
    harness.assert_rest_untouched(root, lineage, source, owned=[*owned, *ENGINE])
