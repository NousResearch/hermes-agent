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

PASS = "slack-adoption"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def execute(root: Path, target: str) -> None:
    whole = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    (step,) = [step for step in whole.steps if step.id == PASS]
    m = api.Migration(whole.source, target, (step,))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [m], reporter=reporter, evidence=detect(installation))
    assert result.completed == 1 and not result.owed
    skipped = [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]
    assert skipped == [True] * len(installation.homes)


def _seed(root: Path) -> None:
    # Recorded identity is not the SessionSource of an incoming Slack lookup.
    routing = root / "sessions"
    routing.mkdir(exist_ok=True)
    (routing / "sessions.json").write_text('''{
      "agent:main:slack:dm:U1": {"session_id":"dm","origin":{"platform":"slack","chat_type":"dm"}},
      "agent:main:slack:channel:C1": {
        "session_id":"channel","origin":{"platform":"slack","chat_type":"channel"}},
      "agent:main:slack:channel:C2": {"session_id":"known","origin":{"platform":"slack","scope_id":"T1"}}
    }''', encoding="utf-8")
    with closing(sqlite3.connect(root / "state.db", isolation_level=None)) as db:
        db.executemany("INSERT INTO sessions(id,source,started_at) VALUES (?,'slack',0)",
                       [("dm",), ("channel",), ("known",)])


def _data(root):
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in (root / "state.db", root / "sessions/sessions.json")}


@pytest.mark.parametrize("target", TARGETS)
def test_settled_store_does_not_choose_slack_claimant(target, tmp_path):
    assert not harness.pass_pairs(PASS, target)
    assert not harness.witnesses("routing-adopt-slack-peer")
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _seed(root)
    before = _data(root)
    execute(root, target)
    execute(root, target)
    assert _data(root) == before


def test_later_store_and_route_remain_byte_identical(tmp_path):
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    _seed(root)
    before = _data(root)
    execute(root, TARGETS[0])
    assert _data(root) == before


def test_empty_commit_intent_leaves_routes_unclaimed(tmp_path):
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    _seed(root)
    before = _data(root)
    child = subprocess.run(
        [sys.executable, "-c", "from test_slack_adoption import execute,Path,sys; "
         "execute(Path(sys.argv[1]),'1.0.2')", str(root)],
        cwd=Path(__file__).parent, capture_output=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_AFTER": "4"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed" and not result.owed
    assert _data(root) == before
