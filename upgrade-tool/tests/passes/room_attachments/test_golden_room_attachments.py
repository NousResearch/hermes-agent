import harness
import pytest
from test_room_attachments import execute

from hermes_upgrade import RELEASES

PAIRS = [p for t in RELEASES[1:] for p in harness.pass_pairs("room-attachments", t)]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden(tmp_path, lineage, source, target):
    """No reference stage holds an older attachment family: the family the reference target shows
    at 0.22.1 came from the driver's first upload (DRIVER.md), which this pass never models, and every
    later source already has both columns and indexes. Owned = nothing; the whole stage stays SOURCE."""
    root = harness.stage(lineage, source, tmp_path / "actual")
    assert not execute(root, target).owed
    harness.assert_rest_untouched(root, lineage, source, owned=ENGINE)


@pytest.mark.parametrize("lineage", ["0.20.0", "0.21.4", "0.22.1"])
@pytest.mark.parametrize("later", RELEASES[RELEASES.index("0.22.1"):])
def test_later(tmp_path, lineage, later):
    root = harness.stage(lineage, later, tmp_path)
    paths = [*root.rglob("state.db"), *root.rglob("shared-state.db")]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    for target in ("0.22.1", later):
        assert not execute(root, target).owed
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before
