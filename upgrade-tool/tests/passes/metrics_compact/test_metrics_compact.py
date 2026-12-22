import sqlite3
import stat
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
def test_export_prune_unit_is_not_split(tmp_path, target):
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
    path.with_name(path.name + '-shm').write_bytes(b'companion')

    def image():
        return {p.relative_to(path.parent): (p.read_bytes(), p.stat().st_ino,
                stat.S_IMODE(p.stat().st_mode), p.stat().st_mtime_ns)
                for p in path.parent.rglob('*') if p.is_file()}

    before = image()
    for _ in range(2):
        assert execute(tmp_path, target) == (True, ())
        assert image() == before
