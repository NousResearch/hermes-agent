import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes.display_read_memory import has_unscannable_display_slots
from hermes_upgrade.passes.registry import steps


@pytest.mark.parametrize("target", RELEASES[RELEASES.index("0.21.2") :])
def test_unread_history_is_unchanged_twice(tmp_path, target):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.executescript("""
            CREATE TABLE schema_version(version INTEGER);
            INSERT INTO schema_version VALUES (25);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, content TEXT,
                active INTEGER, compacted INTEGER, display_identity BLOB, display_order INTEGER);
            INSERT INTO messages VALUES (1,'s','unread',1,0,NULL,NULL),
              (2,'s','unread',0,1,NULL,NULL), (3,'refused','refusal repaired',1,0,NULL,3);
        """)
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    installation = discover(tmp_path)
    source = RELEASES[RELEASES.index(target) - 1]
    step = next(s for s in steps(target) if s.id == "display-read")
    for _ in range(2):
        reporter = Mock(spec=api.Reporter)
        result = run(
            installation,
            [api.Migration(source, target, (step,))],
            reporter=reporter,
            evidence=detect(installation),
        )
        assert not result.owed
        assert reporter.step_finished.call_args.kwargs["skipped"]
        assert before == (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)


@pytest.mark.parametrize(
    "row,expected",
    [
        ((0, 1, 0, None, 2), True),
        ((-1, 0, 1, b"slot", None), True),
        ((1, 1, 0, None, None), False),
        ((0, 0, 0, None, None), False),
        ((-1, 1, 0, b"slot", 2), False),
    ],
)
def test_notice_requires_visible_nonpositive_id_with_missing_slot(tmp_path, row, expected):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute(
            "CREATE TABLE messages(id INTEGER PRIMARY KEY,active,compacted,display_identity,display_order)"
        )
        db.execute("INSERT INTO messages VALUES (?,?,?,?,?)", row)
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    with readonly_views(discover(tmp_path)) as views:
        assert has_unscannable_display_slots(views[0]) is expected
    assert before == (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)


# Same trigger body at both ends: v2026.9.11:hermes_state_common.py:565-575;
# v1.0.2:persistence/sqlite/_schema_ddl.py:634-644. Kept in the test, not the upgrade writer.
_APPEND = """
CREATE TRIGGER IF NOT EXISTS messages_display_order_insert
AFTER INSERT ON messages WHEN new.display_order IS NULL
BEGIN
    UPDATE messages SET display_order = COALESCE((
        SELECT display_order FROM messages
        WHERE session_id = new.session_id AND id <> new.id
          AND (active = 1 OR compacted = 1)
          AND display_identity = new.display_identity AND display_order IS NOT NULL
        ORDER BY display_order LIMIT 1
    ), new.id) WHERE id = new.id;
END;
"""


@pytest.mark.parametrize("prior_order", [None, 1])
def test_tagged_append_observes_whether_predecessor_was_indexed(prior_order):
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.execute(
            "CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,active INT,compacted INT,"
            "display_identity BLOB,display_order INT)"
        )
        db.execute(
            "INSERT INTO messages VALUES (1,'s',1,0,?,?)", (b"key" if prior_order else None, prior_order)
        )
        db.execute(_APPEND)
        db.execute("INSERT INTO messages VALUES(2,'s',1,0,?,NULL)", (b"key",))
        assert db.execute("SELECT display_order FROM messages WHERE id=2").fetchone() == (prior_order or 2,)
