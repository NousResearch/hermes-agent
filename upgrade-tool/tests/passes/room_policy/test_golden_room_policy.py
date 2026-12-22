import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from test_room_policy import after, capacity, catalog, cell, execute, oracle, sql

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover

PAIRS = [p for t in RELEASES[1:] for p in harness.pass_pairs("room-policy", t)]
TABLES = {
    "hosted_room_policy_capacity", "hosted_room_policy_cursors", "hosted_room_policy_threads",
    "hosted_room_policy_events", "hosted_room_policy_watermarks", "hosted_room_policy_publications",
    "hosted_room_policy_transcript", "hosted_room_policy_transcript_state",
}
OBJECTS = TABLES | {f"sqlite_autoindex_{t}_*" for t in TABLES} | {
    "idx_hosted_room_policy_pending", "idx_hosted_room_policy_events_active", "idx_hosted_room_user_thread",
}
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
OWNED = [harness.Owned(key, tables=TABLES, objects=OBJECTS) for key in ("state.db", "shared-state.db")]


def stores(root):
    return [p for p in (*root.rglob("state.db"), *root.rglob("shared-state.db"))
            if ".upgrade" not in p.relative_to(root).parts
            and sql(p, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_rooms'")]


def rows(path, table):
    with closing(sqlite3.connect(path)) as db:
        try:
            return sorted(db.execute(f"SELECT * FROM {table}").fetchall(), key=repr)
        except sqlite3.OperationalError:
            return []


def compare(root, oracle_root, observed, lineage, source, target):
    """Owned: schema and capacity exact against an independent tagged-SQL oracle applied to the
    source stage, and against the reference target wherever its policy catalogue is the same.
    Projection rows (owned by room-replay, DRIVER.md snapshot calls) stay the SOURCE rows.
    Rest: identical to the source stage."""
    for path in stores(root):
        relative = path.relative_to(root)
        wanted = catalog(oracle_root / relative)
        assert catalog(path) == wanted
        assert capacity(path) == capacity(oracle_root / relative)
        reference = observed / relative
        if reference.is_file() and catalog(reference) == wanted:
            assert capacity(path) == capacity(reference)
        for table in sorted(TABLES - {"hosted_room_policy_capacity"}):
            assert rows(path, table) == rows(oracle_root / relative, table)
    harness.assert_rest_untouched(root, lineage, source, owned=[*OWNED, *ENGINE])


@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden(tmp_path, lineage, source, target):
    root = harness.stage(lineage, source, tmp_path / "actual")
    expected = harness.stage(lineage, source, tmp_path / "oracle")
    for path in stores(expected):
        oracle(path, target)
    observed = harness.stage(lineage, target, tmp_path / "target")
    assert not execute(root, target).owed
    compare(root, expected, observed, lineage, source, target)
    if target in ("0.22.1", "0.22.6"):
        # Positive witnesses: the reference target executed exactly these declarations.
        for path in stores(root):
            reference = observed / path.relative_to(root)
            assert catalog(path) == catalog(reference)
            assert capacity(path) == capacity(reference)


@pytest.mark.parametrize("lineage", ["0.20.0", "0.21.0", "0.22.1"])
@pytest.mark.parametrize("later", RELEASES[RELEASES.index("0.22.6"):])
def test_later(tmp_path, lineage, later):
    root = harness.stage(lineage, later, tmp_path)
    paths = [*root.rglob("state.db"), *root.rglob("shared-state.db")]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    for target in ("0.22.6", later):
        result = execute(root, target)
        assert not result.owed
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_capacity_is_the_reference_constant(tmp_path):
    root = harness.stage("0.20.0", "1.0.2", tmp_path)
    assert {tuple(capacity(p)[0]) for p in stores(root)} == {(1, 64)}


def test_crash_recover(tmp_path):
    lineage, source, target = "0.20.0", "0.22.5", "0.22.6"
    root = harness.stage(lineage, source, tmp_path / "actual")
    child = subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; from test_room_policy import execute; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent, capture_output=True, timeout=60,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"}, check=False,
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    expected = harness.stage(lineage, source, tmp_path / "oracle")
    for path in stores(expected):
        oracle(path, target)
    compare(root, expected, harness.stage(lineage, target, tmp_path / "target"), lineage, source, target)
    assert after(target, "0.22.6") and "hosted_room_policy_capacity" in cell(target)[0]
