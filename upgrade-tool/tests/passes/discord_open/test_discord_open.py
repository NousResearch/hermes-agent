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

PASS = "discord-open"
DATUM = "gateway/discord_message_recovery.db"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def execute(root, target):
    s = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(s, target).steps if step.id == PASS]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(s, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs["skipped"], result.owed


def image(path):
    return path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns


SEED = """
CREATE TABLE discord_messages(message_id TEXT PRIMARY KEY,channel_id TEXT,thread_id
TEXT,parent_channel_id TEXT,author_id TEXT,created_at TEXT,status TEXT NOT NULL,replied INTEGER NOT
NULL DEFAULT 0,emoji_ack INTEGER NOT NULL DEFAULT 0,outage_response INTEGER NOT NULL DEFAULT
0,response_message_id TEXT,attempts INTEGER NOT NULL DEFAULT 0,last_attempt_at TEXT,last_error
TEXT,updated_at TEXT NOT NULL,extra BLOB); INSERT INTO
discord_messages(message_id,status,updated_at,extra) VALUES ('m','seen','2001-01-01',x'42');
"""


def seed(root):
    p = root / DATUM
    p.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(p, isolation_level=None)) as db:
        db.executescript(SEED)
    return p


@pytest.mark.parametrize("target", ['0.20.1', "0.22.2", "1.0.2"])
def test_existing_oldest_shape_gets_only_declarations(tmp_path, target):
    path = seed(tmp_path)
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT extra FROM discord_messages").fetchall() == [(b'B',)]
        columns = {r[1]: r[2:5] for r in db.execute('pragma table_info(discord_recovery_cursors)')}
        assert columns['last_message_id'] == ('TEXT', 1, None)
        names = {r[0] for r in db.execute("SELECT name FROM pragma_table_info('discord_messages')")}
        names.update(r[0] for r in db.execute("SELECT name FROM sqlite_schema"))
        assert 'discord_recovery_cursors' in names
    before = image(path)
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


@pytest.mark.parametrize("target", ['0.20.1', "0.22.2", "1.0.2"])
def test_idle_home_does_not_create_store(tmp_path, target):
    assert execute(tmp_path, target) == (True, ())
    assert not (tmp_path / DATUM).exists()


def test_cursor_view_does_not_prevent_scan_declaration(tmp_path):
    path = seed(tmp_path)
    original_mode = path.stat().st_mode
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("CREATE VIEW discord_recovery_cursors AS SELECT 1")
    # v1.0.2:plugins/platforms/discord/recovery.py:64-69.
    with closing(sqlite3.connect(':memory:')) as want:
        want.execute('''CREATE TABLE IF NOT EXISTS discord_recovery_scans (
                scan_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, completed_at TEXT, status TEXT NOT NULL,
                channels TEXT NOT NULL, window_seconds REAL NOT NULL, limit_count INTEGER NOT NULL,
                scanned INTEGER NOT NULL DEFAULT 0, missed INTEGER NOT NULL DEFAULT 0,
                dispatched INTEGER NOT NULL DEFAULT 0, error TEXT
            )''')
        query = "SELECT sql FROM sqlite_master WHERE name='discord_recovery_scans'"
        expected = want.execute(query).fetchone()
    assert execute(tmp_path, '1.0.2') == (False, ())
    assert path.stat().st_mode == original_mode
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(query).fetchone() == expected
        kind = db.execute("SELECT type FROM sqlite_schema WHERE name='discord_recovery_cursors'")
        assert kind.fetchone() == ('view',)
        cols = {r[1]: r[2:5] for r in db.execute('pragma table_info(discord_recovery_scans)')}
        assert cols['limit_count'] == ('INTEGER', 1, None)
        assert cols['missed'] == ('INTEGER', 1, '0')
    before = image(path)
    assert execute(tmp_path, '1.0.2') == (True, ())
    assert image(path) == before


@pytest.mark.parametrize('pair', [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(pair, tmp_path):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    assert not execute(root, pair.to_release)[1]
    actual = harness.snapshot(root)
    source = harness.expected(pair.lineage, pair.from_release)
    target = harness.expected(pair.lineage, pair.to_release)
    for key in actual.keys() | source.keys() | target.keys():
        if key == DATUM or (key.startswith('profiles/') and key.endswith('/' + DATUM)):
            # A request or connected adapter used by DRIVER is not replayed offline.
            reference = target.get(key) if key in source else None
            if key not in actual and reference is None:
                continue
            differences = harness.changes(key, actual.get(key), reference, pair.to_release, expand=True)
            assert not [d.format() for d in differences if d.kind != 'catalog']
    owned = [harness.Owned(DATUM), harness.Owned(f'profiles/*/{DATUM}')]
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release,
                                  owned=[*owned, harness.Owned('.upgrade'), harness.Owned('.upgrade/**')])
    harness.expected.cache_clear()
