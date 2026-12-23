"""A projected orphan earns no credit if a prior constraint matched that row."""

import sqlite3
from contextlib import closing

import pytest
from driver import rolled_back
from test_datum_verification import apply_to

from hermes_upgrade.engine.api import StoreLineage, VerificationError
from hermes_upgrade.engine.runner import MigrationRolledBackError

MATCH = 'CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE c(k REFERENCES p(id)); '
MATCH += 'INSERT INTO p VALUES(9); INSERT INTO c VALUES(9);'
RETARGET = ('DROP TABLE c; CREATE TABLE c(k REFERENCES q(id)); INSERT INTO c VALUES(9);')
COMPOSITE = 'CREATE TABLE p(x,y,PRIMARY KEY(x,y)); INSERT INTO p VALUES(1,2); '
CHILD = 'CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p(x,y)); INSERT INTO c VALUES(1,2);'
REBUILD = 'DROP TABLE c; CREATE TABLE c(a,b,FOREIGN KEY({}) REFERENCES p({}));'


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize(('before', 'change'), [
    # The original p matched; SQLite rewrites the child to reference the dropped p_old.
    pytest.param(MATCH, 'ALTER TABLE p RENAME TO p_old; CREATE TABLE p(id INTEGER PRIMARY KEY); '
                 'INSERT INTO p SELECT * FROM p_old; DROP TABLE p_old;',
                 id='parent-rebuild-rename-copy-drop'),
    # The original p matched; the new q has no matching row.
    pytest.param(MATCH, 'CREATE TABLE q(id INTEGER PRIMARY KEY); ' + RETARGET,
                 id='retarget-new-table-was-matching'),
    # An existing but empty q also cannot inherit tolerance from the formerly matching p.
    pytest.param(MATCH + 'CREATE TABLE q(id INTEGER PRIMARY KEY);', RETARGET,
                 id='retarget-existing-table-was-matching'),
    # The undeclared rename makes projection see no parent; the original p still matched.
    pytest.param(MATCH, 'ALTER TABLE p RENAME TO q; DELETE FROM q;',
                 id='parent-renamed-undeclared-rows-deleted'),
    # Reordering either side makes the final key miss; the original ordered pairs matched.
    pytest.param(COMPOSITE + CHILD, REBUILD.format('b,a', 'x,y') + 'INSERT INTO c VALUES(1,2);',
                 id='composite-child-order-changed'),
    pytest.param(COMPOSITE + CHILD, REBUILD.format('a,b', 'y,x') + 'INSERT INTO c VALUES(1,2);',
                 id='composite-parent-order-changed'),
    # The original implicit PK order matched (1,2); the new PK order does not.
    pytest.param(COMPOSITE + CHILD.replace('p(x,y)', 'p'),
                 'DROP TABLE p; CREATE TABLE p(x,y,PRIMARY KEY(y,x)); INSERT INTO p VALUES(1,2);',
                 id='implicit-composite-parent-pk-reordered'),
    # The original FK on a alone is a subset and matched; adding b must not erase that protection.
    pytest.param(COMPOSITE + 'CREATE UNIQUE INDEX px ON p(x); '
                 'CREATE TABLE c(a REFERENCES p(x),b); INSERT INTO c VALUES(1,5);',
                 REBUILD.format('a,b', 'x,y') + 'INSERT INTO c VALUES(1,5);',
                 id='composite-column-added-breaks-match'),
])
def test_original_match_is_protected(tmp_path, mode, before, change):
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        assert db.execute('PRAGMA journal_mode=' + mode).fetchone() == (mode.lower(),)
        db.executescript(before)
        assert db.execute('PRAGMA foreign_key_check').fetchall() == []
    baseline = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(change))
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == baseline


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize(('sql', 'reason', 'table', 'constraint'), [
    ('DELETE FROM p', 'new-foreign-key-violation', 'c', 0),
    ('DROP TABLE p', 'absent-referenced-table', 'c', 0),
    ('DROP TABLE p; CREATE TABLE p(id)', 'invalid-foreign-key-schema', None, None),
])
def test_fk_failure_attributes(tmp_path, mode, sql, reason, table, constraint):
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript(MATCH)
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(sql))
    error = caught.value.cause
    assert isinstance(error, VerificationError)
    assert (error.reason, error.store, error.table, error.constraint) == (
        reason, 'store', table, constraint)


def test_bad_lineage_attributes(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.executescript(MATCH)
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, lambda c: c.home.store('store', lineage=(StoreLineage('bad', 'c'),))
                 .execute('INSERT INTO p VALUES(10)'))
    error = caught.value.cause
    assert isinstance(error, VerificationError)
    assert (error.reason, error.store, error.table, error.constraint) == (
        'invalid-foreign-key-schema', 'store', 'c', None)


@pytest.mark.parametrize('absent', [False, True])
def test_new_store_fk_attributes(tmp_path, absent):
    def apply(c):
        c.home.store('store').executescript(MATCH + ('DROP TABLE p;' if absent else 'DELETE FROM p;'))
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, apply)
    error = caught.value.cause
    assert isinstance(error, VerificationError)
    assert (error.store, error.table, error.constraint) == ('store', 'c', 0)
    assert error.reason == ('absent-referenced-table' if absent else 'new-foreign-key-violation')


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize(('before', 'change'), [
    # V06: reversing pragma seq without reversing implicit PK order mispairs x and y.
    pytest.param(COMPOSITE + CHILD.replace('p(x,y)', 'p') + 'INSERT INTO c VALUES(5,6);',
                 'INSERT INTO c VALUES(2,1);', id='V06'),
    # F08: STRICT ANY preserves the distinction between text and integer keys.
    pytest.param("CREATE TABLE p(id ANY PRIMARY KEY) STRICT; CREATE TABLE c(k REFERENCES p); "
                 "INSERT INTO c VALUES('1');", 'UPDATE c SET k=1;', id='F08'),
    # F17: implicit final target is absent; the before PK order still controls projection.
    pytest.param(COMPOSITE + 'CREATE TABLE c(a,b); INSERT INTO c VALUES(1,2);',
                 'DROP TABLE p; DROP TABLE c; CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p); '
                 'INSERT INTO c VALUES(1,2);', id='F17'),
    # F19: the changed key only compares equal under the old parent's collation.
    pytest.param("CREATE TABLE p(id TEXT COLLATE NOCASE UNIQUE); CREATE TABLE c(k REFERENCES p(id)); "
                 "INSERT INTO c VALUES('Wide');", "DROP TABLE p; CREATE TABLE p(id TEXT UNIQUE); "
                 "UPDATE c SET k='wide';", id='F19'),
])
def test_fk_comparison_variants(tmp_path, mode, before, change):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript(before)
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(change))


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
def test_two_sources_cannot_claim_one_new_target(tmp_path, mode):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript('CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE a(k REFERENCES p); '
                         'CREATE TABLE b(k REFERENCES p); INSERT INTO b VALUES(9);')

    def apply(c):
        db = c.home.store('store', lineage=(StoreLineage('a', 'z'), StoreLineage('b', 'z')))
        db.executescript('DROP TABLE a; ALTER TABLE b RENAME TO z;')

    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, apply)
    assert isinstance(caught.value.cause, VerificationError)
    assert caught.value.cause.reason == 'invalid-foreign-key-schema'
    assert caught.value.cause.table == 'z'


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize('without_rowid', ['', ' WITHOUT ROWID'])
def test_implicit_key_uses_primary_key_index_collation(tmp_path, mode, without_rowid):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript(f'CREATE TABLE p(id TEXT, PRIMARY KEY(id COLLATE NOCASE)){without_rowid}; '
                         "CREATE TABLE c(k REFERENCES p); INSERT INTO p VALUES('x'); "
                         "INSERT INTO c VALUES('X'),('missing');")
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 2, 'p', 0)]
    # The original 'X' matched the PK index; the old orphan does not grant credit for it.
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(
            "CREATE TABLE q(id TEXT PRIMARY KEY); DROP TABLE c; "
            "CREATE TABLE c(k REFERENCES q); INSERT INTO c VALUES('X'),('missing');"))


def test_projection_requires_a_legal_referenced_key_in_before_schema(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.executescript('CREATE TABLE p(id); CREATE TABLE c(k); INSERT INTO c VALUES(9);')
    # SQLite cannot evaluate the projected FK without a legal parent key.
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(
            'CREATE UNIQUE INDEX px ON p(id); DROP TABLE c; '
            'CREATE TABLE c(k REFERENCES p(id)); INSERT INTO c VALUES(9);'))
    assert isinstance(caught.value.cause, VerificationError)
    assert caught.value.cause.reason == 'unprojectable-foreign-key'



def test_new_store_cannot_declare_lineage_even_when_clean(tmp_path):
    with pytest.raises(MigrationRolledBackError) as caught:
        apply_to(tmp_path, lambda c: c.home.store('store', lineage=(StoreLineage('old', 'c'),))
                 .execute('CREATE TABLE c(k)'))
    assert isinstance(caught.value.cause, VerificationError)
    assert caught.value.cause.reason == 'invalid-foreign-key-schema'
    assert caught.value.cause.table == 'c'



def test_original_orphan_requires_projection_to_also_be_unmatched(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.executescript('CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE q(id INTEGER PRIMARY KEY); '
                         'INSERT INTO q VALUES(9); CREATE TABLE c(k REFERENCES p); INSERT INTO c VALUES(9);')
    # The original declaration missed 9, but the projected final one matched it before deletion.
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(
            'DELETE FROM q; DROP TABLE c; CREATE TABLE c(k REFERENCES q); INSERT INTO c VALUES(9);'))


def test_valid_implicit_index_with_own_collation_can_preserve_old_orphan(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.executescript('CREATE TABLE p(id TEXT, PRIMARY KEY(id COLLATE NOCASE)); '
                         "CREATE TABLE c(k REFERENCES p); INSERT INTO c VALUES('Missing');")
    apply_to(tmp_path, lambda c: c.home.store('store').execute('ALTER TABLE c ADD COLUMN note'))


def test_explicit_parent_collation_is_not_assumed_binary(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.executescript('CREATE TABLE p(id TEXT COLLATE NOCASE UNIQUE); '
                         "CREATE TABLE c(k REFERENCES p(id)); INSERT INTO c VALUES('Missing');")
    apply_to(tmp_path, lambda c: c.home.store('store').execute('ALTER TABLE c ADD COLUMN note'))


def test_distinct_ordinal_can_preserve_its_own_orphan(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.executescript('CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE q(id INTEGER PRIMARY KEY); '
                         'INSERT INTO q VALUES(9); CREATE TABLE c(a REFERENCES p,b REFERENCES q); '
                         'INSERT INTO c VALUES(9,9);')
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 1, 'p', 1)]
    apply_to(tmp_path, lambda c: c.home.store('store').execute('ALTER TABLE c ADD COLUMN note'))
