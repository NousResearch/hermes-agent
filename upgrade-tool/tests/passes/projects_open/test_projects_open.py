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

PASS = "projects-open"
DATUM = "projects.db"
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
CREATE TABLE projects(id TEXT PRIMARY KEY,slug TEXT NOT NULL UNIQUE,name TEXT NOT NULL,description
TEXT,created_at INTEGER NOT NULL,archived INTEGER NOT NULL DEFAULT 0,extra BLOB); INSERT INTO
projects VALUES ('p','example','Example',NULL,1,0,x'42');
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
        assert db.execute("SELECT extra FROM projects").fetchall() == [(b'B',)]
        names = {r[0] for r in db.execute("SELECT name FROM pragma_table_info('projects')")}
        names.update(r[0] for r in db.execute("SELECT name FROM sqlite_schema"))
        assert 'icon' in names
    before = image(path)
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


@pytest.mark.parametrize("target", ['0.20.1', "0.22.2", "1.0.2"])
def test_idle_home_does_not_create_store(tmp_path, target):
    assert execute(tmp_path, target) == (True, ())
    assert not (tmp_path / DATUM).exists()


def test_refused_declaration_preserves_preimage(tmp_path):
    path = seed(tmp_path)
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("CREATE TABLE project_folders(unknown TEXT)")
    before = image(path)
    _, owed = execute(tmp_path, "1.0.2")
    assert len(owed) == 1 and owed[0].kind == "damaged"
    assert image(path) == before


def test_view_does_not_block_independent_projects_declarations(tmp_path):
    path = seed(tmp_path)
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE VIEW project_meta AS SELECT 1')
    assert execute(tmp_path, '1.0.2') == (False, ())
    with closing(sqlite3.connect(path)) as db:
        cols = {r[1]: r[2] for r in db.execute('pragma table_info(projects)')}
        assert cols['board_slug'] == 'TEXT'
        assert db.execute("PRAGMA index_info('idx_project_folders_path')").fetchall() == [(0, 1, 'path')]
        cols = {r[1]: r[2] for r in db.execute('pragma table_info(discovered_repos)')}
        assert cols['label'] == 'TEXT'
        assert db.execute("SELECT type FROM sqlite_schema WHERE name='project_meta'").fetchone() == ('view',)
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
