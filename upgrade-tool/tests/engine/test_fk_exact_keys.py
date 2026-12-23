"""Verification budgets count exact stored keys; parent lookup still follows SQLite."""

import sqlite3
from contextlib import closing

import pytest
from test_datum_verification import apply_to

from hermes_upgrade.engine.api import StoreLineage, VerificationError
from hermes_upgrade.engine.runner import MigrationRolledBackError


@pytest.fixture(params=['WAL', 'DELETE'])
def store(tmp_path, request):
    def seed(sql):
        path = tmp_path / 'store'
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            assert db.execute('PRAGMA journal_mode=' + request.param).fetchone() == (request.param.lower(),)
            db.executescript(sql)
        return path
    return seed


@pytest.mark.parametrize(('parent', 'child', 'old', 'new'), [
    ('TEXT COLLATE NOCASE', '', "'Wide'", "'wide'"),
    ('TEXT', 'COLLATE NOCASE', "'Wide'", "'wide'"),
    ('TEXT COLLATE RTRIM', '', "'trail '", "'trail'"),
    ('INTEGER', '', '1', '1.0'),
    ('INTEGER', '', '1.0', '1'),
    ('INTEGER', '', '1', "'1'"),
    ('INTEGER', '', '1.0', "'1'"),
    ('TEXT', '', "'1'", "X'31'"),
    ('REAL', '', '-0.0', '0.0'),
], ids=['nocase-parent', 'nocase-child', 'rtrim', 'integer-real', 'real-integer',
        'integer-text', 'real-text', 'text-blob', 'signed-zero'])
def test_changed_stored_key_gets_no_credit(tmp_path, store, parent, child, old, new):
    path = store(f'CREATE TABLE p(id {parent} PRIMARY KEY); CREATE TABLE c(k {child} REFERENCES p); '
                 f'INSERT INTO c VALUES({old});')
    before = path.read_bytes()
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, lambda c: c.home.store('store').execute(f'UPDATE c SET k={new}'))
    assert isinstance(caught.value.cause, VerificationError)
    assert caught.value.cause.reason == 'new-foreign-key-violation'
    assert path.read_bytes() == before


def test_exact_multiset_does_not_transfer_credit_between_case_variants(tmp_path, store):
    store('CREATE TABLE p(id TEXT COLLATE NOCASE PRIMARY KEY); CREATE TABLE c(k REFERENCES p); '
          "INSERT INTO c VALUES('LOWER'),('lower');")
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, lambda c: c.home.store('store').execute("UPDATE c SET k='lower'"))
    assert isinstance(caught.value.cause, VerificationError)
    assert caught.value.cause.reason == 'new-foreign-key-violation'


def test_unchanged_non_utf8_text_earns_exact_credit(tmp_path, store):
    path = store('CREATE TABLE p(id TEXT PRIMARY KEY); CREATE TABLE c(k REFERENCES p); '
                 "INSERT INTO c VALUES(CAST(X'FF00' AS TEXT));")
    apply_to(tmp_path, lambda c: c.home.store('store').execute('ALTER TABLE c ADD COLUMN note'))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT typeof(k), hex(k) FROM c').fetchone() == ('text', 'FF00')


@pytest.mark.parametrize('matches', [True, False])
def test_new_parent_index_needs_projection_only_for_unmatched_rows(tmp_path, store, matches):
    path = store('CREATE TABLE p(id); INSERT INTO p VALUES(1); CREATE TABLE c(k); '
                 f'INSERT INTO c VALUES({1 if matches else 9});')

    def apply(c):
        c.home.store('store').executescript('CREATE UNIQUE INDEX px ON p(id); ALTER TABLE c RENAME TO old; '
                                           'CREATE TABLE c(k REFERENCES p(id)); '
                                           'INSERT INTO c SELECT k FROM old; DROP TABLE old;')

    if matches:
        apply_to(tmp_path, apply)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('PRAGMA foreign_key_check').fetchall() == []
            assert db.execute('SELECT k FROM c').fetchall() == [(1,)]
    else:
        with pytest.raises(MigrationRolledBackError) as caught:
            apply_to(tmp_path, apply)
        error = caught.value.cause
        assert isinstance(error, VerificationError)
        assert (error.reason, error.store, error.table, error.constraint) == (
            'unprojectable-foreign-key', 'store', 'c', 0)


@pytest.mark.parametrize('same_ordered_key', [True, False])
def test_projected_implicit_key_uses_only_the_applicable_index(tmp_path, store, same_ordered_key):
    # The old implicit PK matches 'X' via its NOCASE index. Projection onto that same ordered PK
    # therefore refuses. Projection translated to alt instead is explicit and BINARY; it misses
    # 'X' even though alt holds 'x', so the new unmatched key receives credit and can publish.
    path = store('CREATE TABLE p(id TEXT, alt TEXT UNIQUE, PRIMARY KEY(id COLLATE NOCASE)); '
                 "INSERT INTO p VALUES('x','x'); CREATE TABLE c(k); INSERT INTO c VALUES('X');")

    def apply(c):
        db = c.home.store('store', lineage=(StoreLineage('p', 'p', (('id' if same_ordered_key else 'alt',
                                                                   'target'),)),))
        db.executescript('DROP TABLE p; CREATE TABLE p(target TEXT PRIMARY KEY); DROP TABLE c; '
                         "CREATE TABLE c(k REFERENCES p); INSERT INTO c VALUES('X');")

    if same_ordered_key:
        with pytest.raises(MigrationRolledBackError) as caught:
            apply_to(tmp_path, apply)
        assert isinstance(caught.value.cause, VerificationError)
        assert caught.value.cause.reason == 'new-foreign-key-violation'
    else:
        apply_to(tmp_path, apply)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 1, 'p', 0)]


def test_original_superset_does_not_protect_narrower_final_key(tmp_path, store):
    path = store('CREATE TABLE p(x,y,PRIMARY KEY(x,y)); INSERT INTO p VALUES(1,2); '
                 'CREATE TABLE q(x PRIMARY KEY); CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p); '
                 'INSERT INTO c VALUES(1,2);')
    # The old (a,b) FK matched, but is a superset. Only the projected FK on a applies; q was empty.
    apply_to(tmp_path, lambda c: c.home.store('store').executescript(
        'DROP TABLE c; CREATE TABLE c(a REFERENCES q,b); INSERT INTO c VALUES(1,2);'))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 1, 'q', 0)]
