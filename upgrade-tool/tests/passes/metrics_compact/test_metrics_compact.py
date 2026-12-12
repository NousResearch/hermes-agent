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

DATUM = 'telemetry/shared_metrics/metrics.sqlite3'


def execute(root, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == 'metrics-compact']
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(source, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs['skipped'], result.owed


@pytest.mark.parametrize('target', ['0.21.6', '0.23.1', '1.0.2'])
def test_only_proven_exported_duplicates_are_compacted(tmp_path, target):
    path = tmp_path / DATUM
    outbox = path.parent / 'outbox'
    outbox.mkdir(parents=True)
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE TABLE package_outbox(package_id TEXT PRIMARY KEY, payload_json TEXT, '
                   'exported_at TEXT, send_state TEXT, extra TEXT)')
        db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY,value TEXT)')
        db.execute("INSERT INTO telemetry_state VALUES ('schema_version','2')")
        db.executemany('INSERT INTO package_outbox VALUES (?,?,?,?,?)', [
            ('sent', '{"n":1}', '2000', 'sent', 'keep'),
            ('rejected', '{"n":1}', '2000', 'rejected', 'keep'),
            ('pending', '{"n":1}', '2000', 'pending', 'keep'),
            ('unexported', '{"n":1}', None, 'sent', 'keep'),
            ('lost', '{"n":1}', '2000', 'sent', 'keep'),
            ('different', '{"n":1}', '2000', 'rejected', 'keep'),
        ])
    for package in ('sent', 'rejected', 'pending', 'unexported'):
        (outbox / f'{package}.json').write_text('{ "n": 1 }')
    (outbox / 'different.json').write_text('{"n":2}')
    skipped, owed = execute(tmp_path, target)
    assert not skipped
    assert len(owed) == 1 and owed[0].kind == 'damaged'
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute('SELECT package_id,payload_json,extra FROM package_outbox').fetchall()
        assert [key for key, body, _ in rows if body == ''] == ['sent', 'rejected']
        assert {extra for _, _, extra in rows} == {'keep'}
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert [entry.kind for entry in execute(tmp_path, target)[1]] == ['damaged']
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
