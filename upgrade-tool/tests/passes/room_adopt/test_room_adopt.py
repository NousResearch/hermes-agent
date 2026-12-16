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

PASS = "room-adopt"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def execute(root: Path, target: str) -> None:
    whole = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    (step,) = [step for step in whole.steps if step.id == PASS]
    installation = discover(root)
    reporter = Mock(spec=api.Reporter)
    result = run(installation, [api.Migration(whole.source, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    assert result.completed == 1 and not result.owed
    assert {c.kwargs["skipped"] for c in reporter.step_finished.call_args_list} == {True}


def _seed(root: Path) -> list[Path]:
    """A live legacy-authority room the tagged create_room could adopt for a matching request."""
    paths = [p for p in (root / "state.db", root / "shared-state.db") if p.is_file()]
    for path in paths:
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            columns = [row[1] for row in db.execute("PRAGMA table_info(hosted_rooms)")]
            values = {"room_id": "legacy-room", "name": "Old", "members_json": '[{"id":"a"}]',
                      "authority_gateway_id": "legacy", "authority_epoch": 1, "revision": 1, "next_seq": 1,
                      "event_bytes": 0, "created_at": 1.0, "updated_at": 1.0}
            names = [c for c in columns if c in values]
            db.execute(f"INSERT INTO hosted_rooms({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                       [values[c] for c in names])
    return paths


@pytest.mark.parametrize("target", TARGETS)
def test_legacy_room_is_not_adopted_without_a_request(target, tmp_path):
    assert not harness.witnesses("rooms-adopt-legacy-authority")
    root = harness.stage("0.20.0", target, tmp_path)
    paths = _seed(root)
    assert paths
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}
    execute(root, target)
    execute(root, target)
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths} == before
