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


def execute(root, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == 'holographic-open']
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(source, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs['skipped'], result.owed


def image(path):
    return path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns


@pytest.mark.parametrize('target', ['0.20.1', '0.21.0', '0.21.6'])
def test_configured_existing_store(tmp_path, target):
    (tmp_path / 'config.yaml').write_text(
        'plugins: {hermes-memory-store: {db_path: "${HERMES_HOME}/other.db"}}\n',
    )
    path = tmp_path / 'other.db'
    assert execute(tmp_path, target) == (True, ())
    assert not path.exists()
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE TABLE facts(fact_id INTEGER PRIMARY KEY, content TEXT, tags TEXT, '
                   'trust_score REAL, category TEXT, extra BLOB)')
        db.execute("INSERT INTO facts VALUES (7,'preserved','',0.5,'general',x'42')")
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        assert db.execute('SELECT fact_id,extra,hrr_vector FROM facts').fetchall() == [(7, b'B', None)]
        # The tagged constructor does not rebuild existing FTS content.
        assert db.execute("SELECT rowid FROM facts_fts WHERE facts_fts MATCH 'preserved'").fetchall() == []
        db.execute("INSERT INTO facts VALUES (8,'newterm','',0.5,'general',x'50',x'31')")
        assert db.execute("SELECT rowid FROM facts_fts WHERE facts_fts MATCH 'newterm'").fetchall() == [(8,)]
        db.execute('DROP TRIGGER facts_ai')
    assert execute(tmp_path, target) == (False, ())
    before = image(path)
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


def test_declaration_fault_preserves_committed_prefix(tmp_path):
    path = tmp_path / 'memory_store.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE TABLE facts(fact_id INTEGER PRIMARY KEY, content TEXT, tags TEXT)')
    _, owed = execute(tmp_path, '0.21.6')
    assert len(owed) == 1 and owed[0].kind == 'damaged'
    with closing(sqlite3.connect(path)) as db:
        names = {name for (name,) in db.execute('SELECT name FROM sqlite_master')}
    assert {'facts', 'entities', 'fact_entities'} <= names
    assert 'idx_facts_trust' not in names
