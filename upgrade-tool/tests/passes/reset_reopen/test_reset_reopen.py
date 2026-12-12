"""No selected parent means no write, including on an otherwise eligible store."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes.registry import steps


@pytest.mark.parametrize("target", RELEASES[1:])
def test_eligible_children_are_untouched_without_selected_parent(tmp_path, target):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.executescript("""
            CREATE TABLE schema_version(version INTEGER);
            INSERT INTO schema_version VALUES (25);
            CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT, session_key TEXT,
                                  end_reason TEXT, model_config TEXT, ended_at REAL,
                                  source TEXT DEFAULT 'telegram', started_at REAL DEFAULT 10);
            INSERT INTO sessions(id,parent_session_id,session_key,end_reason,model_config,ended_at)
                VALUES ('parent',NULL,'k','idle',NULL,52), ('child','parent','k',NULL,'{"retain":2}',NULL),
                       ('other',NULL,'k','session_reset',NULL,51), ('child2','other','k',NULL,NULL,NULL);
        """)
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    installation = discover(tmp_path)
    source = RELEASES[RELEASES.index(target) - 1]
    reset = next(step for step in steps(target) if step.id == "reset-reopen")
    for _ in range(2):
        reporter = Mock(spec=api.Reporter)
        result = run(
            installation,
            [api.Migration(source, target, (reset,))],
            reporter=reporter,
            evidence=detect(installation),
        )
        assert not result.owed
        assert reporter.step_finished.call_args.kwargs["skipped"]
        assert before == (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
