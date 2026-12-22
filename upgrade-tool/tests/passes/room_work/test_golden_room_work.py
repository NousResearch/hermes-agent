import contextlib
import sqlite3

import harness
import pytest
from test_room_work import WORK, catalog, execute, sql

from hermes_upgrade import RELEASES

PAIRS = [p for t in RELEASES[1:] for p in harness.pass_pairs("room-work", t)]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
TRIGGERS = {f"trg_{t}_{kind}" for t in WORK[:2] for kind in (
    "budget_v4_insert", "budget_v4_update", "immutable_v2", "delete_v2", "replace_v2")} | {
    "trg_work_pending_outcome_v2", "trg_work_authority_transition_v2", "trg_work_authority_transition_v3",
    "trg_work_invalid_insert", "trg_work_invalid_update", "trg_work_invalid_delete"}
OBJECTS = set(WORK) | TRIGGERS | {f"sqlite_autoindex_{t}_*" for t in WORK}
OWNED = [harness.Owned(key, tables=set(WORK), objects=OBJECTS) for key in ("state.db", "shared-state.db")]


def stores(root):
    return [p for p in (*root.rglob("state.db"), *root.rglob("shared-state.db"))
            if ".upgrade" not in p.relative_to(root).parts]


@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden(tmp_path, lineage, source, target):
    """Owned work objects equal the reference TARGET wherever the source already had the family (the
    1.0.1 budget bodies and v3 authority trigger are the positive witnesses); a placement without a
    family stays without one (the reference created it on a first capture). Rows stay SOURCE rows."""
    root = harness.stage(lineage, source, tmp_path / "actual")
    before = harness.stage(lineage, source, tmp_path / "source")
    observed = harness.stage(lineage, target, tmp_path / "target")
    assert not execute(root, target).owed
    witnessed = 0
    for path in stores(root):
        relative = path.relative_to(root)
        had = catalog(before / relative)
        if not any(row[1] in WORK for row in had):
            assert catalog(path) == had
            continue
        assert catalog(path) == catalog(observed / relative)
        witnessed += catalog(path) != had
        for table in WORK:
            with contextlib.suppress(sqlite3.OperationalError):
                assert sql(path, f"SELECT * FROM {table}") == sql(before / relative, f"SELECT * FROM {table}")
    assert witnessed == 0 or target in ("1.0.1",)
    harness.assert_rest_untouched(root, lineage, source, owned=[*OWNED, *ENGINE])


@pytest.mark.parametrize("lineage", ["0.20.0", "0.22.1", "1.0.0"])
@pytest.mark.parametrize("later", RELEASES[RELEASES.index("1.0.1"):])
def test_later(tmp_path, lineage, later):
    root = harness.stage(lineage, later, tmp_path)
    paths = stores(root)
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    for target in ("1.0.1", later):
        assert not execute(root, target).owed
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before
