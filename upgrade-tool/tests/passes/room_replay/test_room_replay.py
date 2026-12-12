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
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.room_replay_memory import members
from hermes_upgrade.routines.rooms_policy_replay import VARIANTS

TARGETS = [t for t, passes in plan.PLANS.items() if "room-replay" in passes]
PAIRS = [p for t in TARGETS for p in harness.pass_pairs("room-replay", t)]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def execute(root, target):
    install = discover(root)
    (step,) = (s for s in registry.steps(target) if s.id == "room-replay")
    previous = RELEASES[RELEASES.index(target) - 1]
    reporter = Mock(spec=Reporter)
    result = run(install, [Migration(previous, target, (step,))], evidence=detect(install), reporter=reporter)
    assert result.completed == result.total == 1 and not result.owed
    assert [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list] == [True]


def fixture(root, cursor):
    path = root / "state.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, authority_gateway_id TEXT,
                authority_epoch INTEGER, next_seq INTEGER, disbanded_at REAL);
            INSERT INTO hosted_rooms VALUES ('local','install:11111111111111111111111111111111',1,4,NULL);
            CREATE TABLE hosted_room_events(room_id TEXT,seq INTEGER,kind TEXT,payload_json TEXT);
            INSERT INTO hosted_room_events VALUES ('local',1,'message.user','{"thread_id":"topic"}'),
                ('local',2,'turn.failed','{"thread_id":"topic","task_id":"job"}'),
                ('local',3,'room.stop_requested','{}');
            CREATE TABLE hosted_room_policy_cursors(room_id TEXT PRIMARY KEY,through_seq INTEGER,
                stopped_through_seq INTEGER, updated_at REAL);
            CREATE TABLE hosted_room_policy_publications(room_id TEXT,task_id TEXT,kind TEXT,
                execution_generation INTEGER,seq INTEGER);
        """)
        if cursor is not None:
            db.execute("INSERT INTO hosted_room_policy_cursors VALUES ('local',?,0,0)", (cursor,))
    (root / "install_id").write_text("1" * 32)
    return path


def fingerprint(path):
    stat = path.stat()
    return path.read_bytes(), stat.st_ino, stat.st_mtime_ns


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("cursor", [None, 0, 1, 2, 3, 5])
def test_no_live_room_selected(tmp_path, target, cursor):
    path = fixture(tmp_path, cursor)
    before = fingerprint(path)
    execute(tmp_path, target)
    execute(tmp_path, target)
    assert fingerprint(path) == before


def test_no_store_is_probed_to_guess_the_live_binding():
    ctx = Mock()
    assert tuple(members(ctx)) == ()
    assert not ctx.mock_calls


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_routine_refuses_to_probe_or_write_without_live_selection(variant):
    work, state = Mock(), Mock()
    assert not variant.pending(work, state)
    assert variant.run(work, state) is None
    assert not work.mock_calls and not state.mock_calls


@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden_no_offline_ownership(tmp_path, lineage, source, target):
    root = harness.stage(lineage, source, tmp_path)
    execute(root, target)
    harness.assert_rest_untouched(root, lineage, source, owned=ENGINE)


def test_recovery_keeps_unsynced_room(tmp_path):
    path = fixture(tmp_path, 0)
    before = fingerprint(path)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_room_replay import execute, Path, sys; execute(Path(sys.argv[1]), '1.0.2')",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_AFTER": "4",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    execute(tmp_path, "1.0.2")
    assert fingerprint(path) == before
