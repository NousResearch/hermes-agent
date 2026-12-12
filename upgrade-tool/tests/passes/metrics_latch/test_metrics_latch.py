import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry


@pytest.mark.parametrize('target', ['1.0.0', '1.0.1', '1.0.2'])
def test_offline_does_not_select_a_daily_latch(tmp_path, target):
    path = tmp_path / 'telemetry/shared_metrics/metrics.sqlite3'
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY, value TEXT NOT NULL, extra BLOB)')
        db.execute('INSERT INTO telemetry_state VALUES (?,?,?)',
                   ('daily_once:hermes.feature_disabled.count:{"event":"denied","kind":"a@b","name":"x"}',
                    '2026-09-10', b'keep'))
        db.execute('INSERT INTO telemetry_state VALUES (?,?,?)', ('schema_version', '2', b'keep'))
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == 'metrics-latch']
    installation = discover(tmp_path)
    for _ in range(2):
        reporter = Mock(spec=Reporter)
        result = run(installation, [Migration(source, target, (step,))], reporter=reporter,
                     evidence=detect(installation))
        assert reporter.step_finished.call_args.kwargs['skipped'] and not result.owed
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
