import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.machine import Machine

DATUM = 'telemetry/shared_metrics/metrics.sqlite3'
TARGETS = ('1.0.0', '1.0.1', '1.0.2')
FEATURE = 'daily_once:hermes.feature_disabled.count:'
DESKTOP = 'daily_once:hermes.desktop.feature_use:'
CONFIG = 'daily_once:hermes.config.off_default:'
BASE = FEATURE + '{"event":"disabled","kind":"plugin","name":"a@b"}'
EXPIRED = DESKTOP + '{"area":"projects"}'
ODD = DESKTOP + '{"area":"terminal_pane"}'
SETTING = CONFIG + '{"origin":"custom","setting":"agent.max_turns"}'
UNRELATED = DESKTOP + '{"area":"browser_pane"}@2020-01-01'
DDL = 'CREATE TABLE telemetry_state(key TEXT PRIMARY KEY, value TEXT NOT NULL, extra BLOB)'


def execute(root, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == 'metrics-latch']
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(source, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs['skipped'], result.owed


def image(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, stat.S_IMODE(info.st_mode), info.st_mtime_ns


def rows(db):
    return db.execute('SELECT * FROM telemetry_state ORDER BY key').fetchall()


def seed(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(DDL)
        db.executemany('INSERT INTO telemetry_state VALUES (?,?,?)',
                       [(key, day, b'keep') for key, day in data])


def oracle(db, base, now):
    # v1.0.0 through v1.0.2: shared_metrics.py:367-377.
    cutoff = (now.astimezone(UTC).date() - timedelta(days=30)).isoformat()
    with db:
        db.execute("INSERT OR IGNORE INTO telemetry_state(key, value)"
                   " SELECT ? || '@' || value, value FROM telemetry_state WHERE key = ?", (base, base))
        db.execute("DELETE FROM telemetry_state WHERE key = ? OR (key > ? AND key < ? AND value < ?)",
                   (base, f'{base}@', f'{base}@\uffff', cutoff))


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('second', [-1, 1])
@pytest.mark.parametrize('bases', [(BASE,), (BASE, EXPIRED, ODD, SETTING)])
def test_eligible_old_bases_match_sqlite(tmp_path, monkeypatch, target, second, bases):
    now = datetime(2026, 9, 12, 2, tzinfo=timezone(timedelta(hours=2))) + timedelta(seconds=second)
    machine = replace(Machine.current(), now=lambda: now)
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    old = {BASE: '2026-09-10', EXPIRED: '2020-01-01', ODD: 'not-a-day', SETTING: '2026-09-01'}
    data = [(base, old[base]) for base in bases] + [
        (BASE + '@2026-09-10', '2026-09-11'),  # existing destination wins
        (BASE + '@2026-08-12', '2026-08-12'),  # survives only before midnight UTC
        (BASE + '@2026-08-13', '2026-08-13'),
        (BASE + '@2026-08-11', '2026-08-11'),
        (UNRELATED, '2020-01-01'),
        ('schema_version', '2'),
        (FEATURE + '{"event":"denied","kind":"plugin","name":"x"}', '2020'),
        (FEATURE + '{"event":"disabled","kind":"plugin","name":"-bad"}', '2020'),
        (FEATURE + '{"event":"disabled","kind":"plugin","name":"x","surface":"tui"}', '2020'),
        (DESKTOP + '{"area":"invented"}', '2020'),
        (DESKTOP + '{"area": "projects"}', '2020'),
        (DESKTOP + '{', '2020'),
        (CONFIG + '{"origin":"custom","setting":"agent.unknown_option"}', '2020'),
        (CONFIG + '{"origin":"custom","setting":"telemetry.shared_metrics.enabled"}', '2020'),
        ('other:' + BASE, '2020'),
    ]
    path = tmp_path / DATUM
    expected = tmp_path / 'oracle' / 'expected.db'
    seed(path, data)
    seed(expected, data)
    initial_mode = image(path)[2]
    with closing(sqlite3.connect(expected)) as db:
        for base in bases:
            oracle(db, base, now)
        want = rows(db)
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert rows(db) == want
    before = image(path)
    assert before[2] == initial_mode
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


@pytest.mark.parametrize('target', TARGETS)
def test_absent_and_dated_only_are_not_written(tmp_path, target):
    path = tmp_path / DATUM
    assert execute(tmp_path, target) == (True, ())
    assert not path.exists()
    seed(path, [(UNRELATED, '2020-01-01'), ('schema_version', '2')])
    before = image(path)
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


@pytest.mark.parametrize('target', TARGETS)
def test_desktop_area_must_be_in_target_contract(tmp_path, target):
    # v1.0.1:shared_metrics_contract.py:708-709 adds the sidebar messaging areas.
    base = DESKTOP + '{"area":"sidebar_messaging_eligible"}'
    path = tmp_path / DATUM
    seed(path, [(base, '9999-12-31')])
    assert execute(tmp_path, target) == (target == '1.0.0', ())
    with closing(sqlite3.connect(path)) as db:
        expected = [(base, '9999-12-31', b'keep')] if target == '1.0.0' else [
            (base + '@9999-12-31', '9999-12-31', None),
        ]
        assert rows(db) == expected


@pytest.mark.parametrize('statement', [
    'CREATE VIEW observer AS SELECT * FROM telemetry_state',
    'CREATE TRIGGER observer AFTER DELETE ON telemetry_state BEGIN SELECT 1; END',
    'CREATE TABLE observer(ref TEXT REFERENCES telemetry_state(key) ON DELETE CASCADE)',
])
def test_observable_lazy_write_is_left_to_hermes(tmp_path, statement):
    path = tmp_path / DATUM
    seed(path, [(BASE, '2026-09-10')])
    with closing(sqlite3.connect(path)) as db:
        db.execute(statement)
    before = image(path)
    assert execute(tmp_path, '1.0.2') == (True, ())
    assert image(path) == before


@pytest.mark.parametrize('target', ['1.0.0', '1.0.1', '1.0.2'])
def test_offline_does_not_select_a_daily_latch(tmp_path, target):
    path = tmp_path / DATUM
    seed(path, [(FEATURE + '{"event":"denied","kind":"plugin","name":"x"}', '2026-09-10'),
                ('schema_version', '2')])
    before = image(path)
    for _ in range(2):
        assert execute(tmp_path, target) == (True, ())
        assert image(path) == before
