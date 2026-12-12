import sqlite3
from contextlib import closing
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan, registry

PASS = "project-roots"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


@pytest.mark.parametrize("target", TARGETS)
def test_unanimous_historical_peers_do_not_prove_current_git_root(tmp_path, target):
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    path = root / "state.db"
    cwd = str(tmp_path / "does-not-exist")
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.executemany(
            "INSERT INTO sessions(id,source,started_at,cwd,git_repo_root,archived) VALUES (?,'cli',0,?,?,?)",
            [(name, cwd, repo, archived) for name, repo, archived in (
                ("old1", "/old-repo", 0), ("old2", "/old-repo", 1),
                ("active", "", 0), ("archived", None, 1),
            )],
        )
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == PASS]
    for _ in range(2):
        reporter = Mock(spec=Reporter)
        installation = discover(root)
        result = run(installation, [Migration(source, target, (step,))],
                     reporter=reporter, evidence=detect(installation))
        assert result.completed == 1 and not result.owed
        assert reporter.step_finished.call_args.kwargs["skipped"]
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
