import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan, registry

PASS = "worker-retag"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
NOTICE = "state-backfills-worker-prefix"
RECEIPT = "kanban_worker_source_retagged:"
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def execute(root: Path, target: str):
    m = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    (step,) = [s for s in m.steps if s.id == PASS]
    (notice,) = [n for n in m.notices if n.id == NOTICE]
    only = api.Migration(m.source, target, (step,), notices=(notice,))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [only], reporter=reporter, evidence=detect(installation))
    assert result.completed == 1
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], result.owed


def _receipts(tree):
    return {
        path: {
            r["key"]: r["value"]
            for r in e.get("tables", {}).get("state_meta", {}).get("rows", ())
            if r["key"].startswith(RECEIPT)
        }
        for path, e in tree.items()
        if path.endswith("state.db")
    }


@pytest.mark.parametrize("pair", [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(pair, tmp_path):
    # DRIVER calls the direct SQL with synthetic roots already stamped on both stages.
    source = harness.expected(pair.lineage, pair.from_release)
    target = harness.expected(pair.lineage, pair.to_release)
    assert {k: v for k, v in _receipts(source).items() if v} == {
        k: v for k, v in _receipts(target).items() if v
    }
    root = harness.stage(pair.lineage, pair.to_release, tmp_path)
    ownership = [harness.Owned("state.db", rows={"state_meta": lambda r: r["key"].startswith(RECEIPT)})]
    assert execute(root, pair.to_release) == ([True] * len(discover(root).homes), ())
    harness.assert_owned_matches(root, pair.lineage, pair.from_release, owned=ownership)
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=ownership)
    harness.assert_rest_untouched(root, pair.lineage, pair.to_release, owned=[*ownership, *ENGINE])
    harness.expected.cache_clear()


def _seed(root: Path) -> str:
    prefix = str(root / "kanban/workspaces")
    with closing(sqlite3.connect(root / "state.db", isolation_level=None)) as db:
        db.execute("DELETE FROM state_meta WHERE key LIKE 'kanban_worker_source_retagged:%'")
        db.executemany(
            "INSERT INTO sessions(id,source,cwd,started_at) VALUES (?,?,?,0)",
            [
                ("slash", "cli", prefix + "/child"),
                ("backslash", "cli", prefix + "\\child"),
                ("explicit", "acp", prefix),
                ("neighbor", "cli", prefix + "etc"),
            ],
        )
    return prefix


@pytest.mark.parametrize("target", TARGETS)
def test_never_retags_or_stamps_without_default_spawn(target, tmp_path):
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    (root / "kanban.db").touch()
    _seed(root)
    path = root / "state.db"
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    for _ in range(2):
        skipped, (entry,) = execute(root, target)
        assert skipped == [True] and "worker conversations" in entry.message
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
