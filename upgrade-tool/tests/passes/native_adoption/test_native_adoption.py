import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.native_adoption import BINDING, VARIANTS

PASS = "native-adoption"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
ONLY = Registry({t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}, plan.PASSES, {PASS: BINDING}, VARIANTS)


def execute(root: Path, target: str) -> list[bool]:
    m = api.Migration(RELEASES[RELEASES.index(target) - 1], target, ONLY.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [m], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1 and not result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _seed(home: Path) -> None:
    # The tagged route/owner guards cannot run without an actor even when Desktop/CLI history
    # is otherwise eligible (v0.22.1 hermes_state_local_migration.py:14-33). A GUI Nous stamp
    # is also not a host-owner login (v1.0.2 session_rules/legacy_local.py:161-189).
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as db:
        db.executemany(
            "INSERT INTO sessions(id,source,started_at,ended_at,model,cwd,user_id)"
            " VALUES (?,?,1,2,'m','/old',?)",
            [("legacy-cli", "cli", None), ("legacy-gui", "gui", "nous:owner"),
             ("legacy-desktop", "desktop", "nous:owner"), ("legacy-mobile", "mobile", None)],
        )
        # An import binding names a principal, but the live transport check still comes first.
        db.execute("INSERT INTO state_meta(key,value) VALUES (?,?)", (
            "gateway.history_control.v1.legacy-cli", '["default","native:owner"]',
        ))


def _stores(root: Path) -> list[tuple[str, bytes, int]]:
    return [(str(p.relative_to(root)), p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("state.db*")) if p.is_file()]


def _assert_unchanged(root: Path, before: dict, stores: list[tuple[str, bytes, int]]) -> None:
    actual = harness.snapshot(root)
    assert {k: v for k, v in actual.items() if k != ".upgrade" and not k.startswith(".upgrade/")} == before
    assert _stores(root) == stores


@pytest.mark.parametrize("target", TARGETS)
def test_settled_schema_preserves_even_plausible_native_history(target: str, tmp_path: Path) -> None:
    assert not harness.pass_pairs(PASS, target)
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    before, stores = harness.snapshot(root), _stores(root)
    assert execute(root, target) == [True]
    assert execute(root, target) == [True]
    _assert_unchanged(root, before, stores)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("lineage", ["0.20.0", "0.22.1", "fresh-0.22.1"])
def test_later_stages_are_byte_identical(lineage: str, target: str, tmp_path: Path) -> None:
    root = harness.stage(lineage, target, tmp_path)
    before = _stores(root)
    assert execute(root, TARGETS[0]) == [True] * len(discover(root).homes)
    assert _stores(root) == before


def test_refusal_precedes_store_read_when_store_is_not_sqlite(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    path.write_bytes(b"not opened by native adoption")
    assert execute(tmp_path, TARGETS[0]) == [True]
    assert path.read_bytes() == b"not opened by native adoption"


def test_recovery_after_empty_commit_intent_leaves_history_unbound(tmp_path: Path) -> None:
    target = TARGETS[-1]
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    before, stores = harness.snapshot(root), _stores(root)
    child = subprocess.run(
        [sys.executable, "-c", "from test_native_adoption import execute, Path, sys; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             # TXN_BEGIN, STEP_DONE, VERIFIED, COMMIT_INTENT (no staged native writes).
             "HERMES_UPGRADE_CRASH_AFTER": "4"},
    )
    assert child.returncode == 70, child.stderr
    journal = (root / ".upgrade/journal.jsonl").read_text(encoding="utf-8").splitlines()
    intent = json.loads(journal[-1])
    assert intent["type"] == "COMMIT_INTENT" and intent["data"]["operations"] == []
    result = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    _assert_unchanged(root, before, stores)
    assert execute(root, target) == [True]
