"""boot-record writes nothing: the record attests a real bootstrap of a code tree (no input in the home)."""

import json
from pathlib import Path

import harness
import pytest
from home_common import apply

from hermes_upgrade.passes import plan

PASS = "boot-record"
TARGETS = [t for t, passes in plan.PLANS.items() if PASS in passes]


def files(root: Path) -> dict:
    return {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in root.rglob("*")
            if p.is_file() and ".upgrade" not in p.parts}


@pytest.mark.parametrize("target", TARGETS)
def test_no_record_is_synthesized(tmp_path, target):
    root = tmp_path / "home"
    (root / "profiles/work").mkdir(parents=True)
    (root / "config.yaml").write_text("model: x\n")
    (root / "profiles/work/config.yaml").write_text("model: x\n")
    # A pending retry of an earlier bootstrap stays exactly as it is.
    record = root / "installs/0123456789abcdef/bootstrap/default.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"schemaVersion": 1, "identity": "old", "results": {"migrate_config": {
        "failed_step": 3}}}))
    before = files(root)
    assert apply(root, target, PASS)[0] == [True]
    assert files(root) == before


def test_later_stage_unchanged(tmp_path):
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    before = files(root)
    for target in ("0.21.6", "1.0.2"):
        assert apply(root, target, PASS)[0] == [True]
    assert files(root) == before
