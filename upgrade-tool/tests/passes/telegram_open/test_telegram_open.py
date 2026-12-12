import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry

PASS = "telegram-open"
BIND = "telegram_dm_topic_bindings"


def execute(root: Path, target: str):
    m = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    (step,) = [s for s in m.steps if s.id == PASS]
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(
        installation,
        [api.Migration(m.source, target, (step,))],
        reporter=reporter,
        evidence=detect(installation),
    )
    assert result.completed == 1
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], result.owed


def _seed(root: Path):
    with closing(sqlite3.connect(root / "state.db", isolation_level=None)) as db:
        db.executescript(f"""
            INSERT INTO sessions(id,source,started_at) VALUES ('s','telegram',0);
            CREATE TABLE {BIND} (
                chat_id TEXT NOT NULL,thread_id TEXT NOT NULL,user_id TEXT NOT NULL,
                session_key TEXT NOT NULL,session_id TEXT REFERENCES sessions(id),
                managed_mode TEXT NOT NULL,linked_at REAL,updated_at REAL,undeclared TEXT,
                PRIMARY KEY(chat_id,thread_id)
            );
            INSERT INTO {BIND} VALUES ('c','t','u','route','s','auto',1,2,'drop');
        """)


@pytest.mark.parametrize("target", ["0.20.1", "0.21.1", "1.0.2"])
def test_idle_legacy_topic_store_is_untouched(tmp_path, target):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, started_at REAL);"
                         "CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT);")
    _seed(tmp_path)
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    for _ in range(2):
        assert execute(tmp_path, target) == ([True], ())
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
