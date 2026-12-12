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
from hermes_upgrade.passes import plan, registry

PASS = "resume-import"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
NOTICE = "state-backfills-rejected-import"


def execute(root: Path, target: str) -> None:
    whole = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    steps = tuple(step for step in whole.steps if step.id == PASS)
    assert len(steps) == 1
    notices = tuple(notice for notice in whole.notices if notice.id == NOTICE)
    assert bool(notices) == (target in RELEASES[RELEASES.index("0.22.3"):])
    m = api.Migration(whole.source, target, steps, notices=notices)
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [m], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1 and not result.owed
    calls = reporter.step_finished.call_args_list
    assert [c.kwargs["skipped"] for c in calls] == [True] * len(installation.homes)


def _seed(root: Path) -> None:
    # Actual source-side history, but no RPC. The released request gate runs before export.
    # A rejected ID or retired donor alone does not establish a pending request.
    with closing(sqlite3.connect(root / "state.db", isolation_level=None)) as db:
        db.executemany(
            "INSERT INTO sessions(id,source,title,started_at,archived) VALUES (?,'cli',?,0,?)",
            [("stranded", "Same title", 0), ("control\x1fid", "Control", 0), ("retired", "Retired", 1)],
        )
    child = root / "profiles/recipient"
    child.mkdir(parents=True, exist_ok=True)
    # Same settled schema and distinct store. Matching title is not permission to move donor history.
    with closing(sqlite3.connect(root / "state.db")) as source, closing(
        sqlite3.connect(child / "state.db", isolation_level=None),
    ) as dest:
        source.backup(dest)
        dest.execute("DELETE FROM sessions")
        dest.execute("INSERT INTO sessions(id,source,title,started_at) VALUES ('other','cli','Same title',0)")


def _stores(root: Path) -> dict:
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob("state.db*") if p.is_file()}


@pytest.mark.parametrize("target", TARGETS)
def test_settled_store_does_not_infer_requested_lineage(target: str, tmp_path: Path) -> None:
    assert not harness.pass_pairs(PASS, target)
    assert not harness.witnesses("sessions-stranded-lineage")
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    before = _stores(root)
    execute(root, target)
    execute(root, target)
    assert _stores(root) == before


def test_earlier_pass_leaves_newer_datums_unchanged(tmp_path: Path) -> None:
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    _seed(root)
    assert detect(discover(root)).later_than("root", "state.db", TARGETS[0])
    before = _stores(root)
    execute(root, TARGETS[0])
    assert _stores(root) == before


def test_no_offline_request_means_no_store_read_by_pass(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    path.write_bytes(b"not opened by resume-import or S04")
    execute(tmp_path, TARGETS[-1])
    assert path.read_bytes() == b"not opened by resume-import or S04"


def test_empty_commit_intent_recovers_without_import_or_retirement(tmp_path: Path) -> None:
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    before = _stores(root)
    child = subprocess.run(
        [sys.executable, "-c", "from test_resume_import import execute, Path, sys; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), "1.0.2"],
        cwd=Path(__file__).parent, capture_output=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_AFTER": "4"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed" and not result.owed
    assert _stores(root) == before
    execute(root, "1.0.2")
