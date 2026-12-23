"""Confirmation regressions for SQLite-native parent lookup and refusal diagnostics."""

import sqlite3
from contextlib import closing

import pytest
from test_datum_verification import apply_to

from hermes_upgrade.engine.api import VerificationError
from hermes_upgrade.engine.runner import MigrationRolledBackError


def _seed(root, mode, sql):
    path = root / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        assert db.execute('PRAGMA journal_mode=' + mode).fetchone() == (mode.lower(),)
        db.executescript(sql)
        findings = db.execute('PRAGMA main.foreign_key_check').fetchall()
    return path, findings


def _refuse(root, path, sql, reason, table, ordinal, *values):
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(root, lambda ctx: ctx.home.store('store').executescript(sql))
    cause = caught.value.cause
    assert isinstance(cause, VerificationError)
    assert (cause.reason, cause.store, cause.table, cause.constraint) == (reason, 'store', table, ordinal)
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
    for failure in (caught.value, cause, cause.__cause__):
        assert all(value not in str(failure) and value not in repr(failure) for value in values)
    return cause


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize('shadow', ['pragma_table_info', 'pragma_table_xinfo', 'pragma_foreign_key_list',
                                    'pragma_index_list', 'pragma_index_xinfo'])
def test_pragma_name_does_not_shadow_native_metadata(tmp_path, mode, shadow):
    path, findings = _seed(tmp_path, mode,
                           f'CREATE TABLE "{shadow}"(k);'
                           'CREATE TABLE p(k INTEGER PRIMARY KEY);'
                           'CREATE TABLE q(k TEXT PRIMARY KEY);'
                           'CREATE TABLE "select"("k"" column" REFERENCES p, other REFERENCES q);'
                           'INSERT INTO "select" VALUES(2,\'old orchard\');')
    assert len(findings) == 2
    apply_to(tmp_path, lambda ctx: ctx.home.store('store').execute('ALTER TABLE "select" ADD COLUMN note'))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('PRAGMA main.foreign_key_check').fetchall() == findings
    cause = _refuse(tmp_path, path, 'DROP TABLE q; INSERT INTO "select" VALUES(NULL,\'new orchard\',NULL)',
                    'absent-referenced-table', 'select', 0, 'old orchard', 'new orchard')
    assert '("select" -> "q")' in str(cause)


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize(('parent', 'reference', 'existing_count'), [
    ('UNIQUE(k,k)', 'p(k,k)', 1),
    ('PRIMARY KEY(k,k)', 'p', 2),
    ('UNIQUE(k,k,l)', 'p(k,l,l)', 1),
    ('PRIMARY KEY(k,l,k)', 'p', 2),
])
def test_repeated_referenced_index_positions(tmp_path, mode, parent, reference, existing_count):
    width = parent.count(',') + 1
    cols = ('a', 'b', 'd')[:width]
    first = '1,3' if width == 2 else '1,2,3'
    matched = '1,1' if width == 2 else '1,2,1'
    values = first + '),(' + matched + '),(' + ('4,4' if width == 2 else '4,4,4') + '),(' + (
        '1,NULL' if width == 2 else '1,2,NULL')
    path, findings = _seed(tmp_path, mode,
                           f'CREATE TABLE p(k INTEGER,l INTEGER,{parent}); INSERT INTO p VALUES(1,2);'
                           f'CREATE TABLE c({",".join(cols)},FOREIGN KEY({",".join(cols)}) '
                           f'REFERENCES {reference}); INSERT INTO c VALUES({values});')
    assert len(findings) == existing_count
    apply_to(tmp_path, lambda ctx: ctx.home.store('store').execute('ALTER TABLE c ADD COLUMN note'))
    _refuse(tmp_path, path, 'DELETE FROM p', 'new-foreign-key-violation', 'c', 0)


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
def test_unmapped_parent_column_and_illegal_projected_key_have_distinct_reasons(tmp_path, mode):
    path, findings = _seed(tmp_path, mode,
                           'CREATE TABLE p(k,alt); CREATE TABLE "odd"" table"(k);'
                           'INSERT INTO "odd"" table" VALUES(\'first orchard\');')
    assert not findings
    for target, reason in [('gone', 'invalid-foreign-key-schema'), ('alt', 'unprojectable-foreign-key')]:
        _refuse(tmp_path, path,
                f'DROP TABLE p; CREATE TABLE p({target} UNIQUE); DROP TABLE "odd"" table";'
                f'CREATE TABLE "odd"" table"(k REFERENCES p({target}));'
                'INSERT INTO "odd"" table" VALUES(\'first orchard\');',
                reason, 'odd" table', 0, 'first orchard')
