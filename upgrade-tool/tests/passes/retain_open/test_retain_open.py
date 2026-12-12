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

PASS = 'retain-open'
DATUM = 'retaindb_queue.db'
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def execute(root, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == PASS]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(source, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs['skipped'], result.owed


def image(path):
    return path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns


@pytest.mark.parametrize('target', ['0.20.1', '0.22.1', '0.23.5'])
def test_declaration_only(tmp_path, target):
    path = tmp_path / DATUM
    assert execute(tmp_path, target) == (True, ())
    assert not path.exists()
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('PRAGMA user_version=0')  # interrupted empty opener
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        cols = db.execute('PRAGMA table_info(pending)').fetchall()
        assert [r[1] for r in cols] == [
            'id', 'user_id', 'session_id', 'messages_json', 'created_at', 'last_error',
        ]
        db.execute('ALTER TABLE pending ADD COLUMN extension BLOB')
        db.execute("INSERT INTO pending(messages_json, extension) VALUES ('{{', x'42')")
        assert db.execute('SELECT * FROM sqlite_sequence').fetchall() == [('pending', 1)]
    before = image(path)
    for _ in range(2):
        assert execute(tmp_path, target) == (True, ())
        assert image(path) == before


def test_name_collision_keeps_preimage(tmp_path):
    path = tmp_path / DATUM
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE VIEW pending AS SELECT 1')
    before = image(path)
    _, owed = execute(tmp_path, '0.23.5')
    assert len(owed) == 1 and owed[0].kind == 'damaged'
    assert image(path) == before


@pytest.mark.parametrize('pair', [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(pair, tmp_path):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    assert execute(root, pair.to_release) == (True, ())
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release, owned=[harness.Owned('.upgrade/**')])
    harness.expected.cache_clear()
