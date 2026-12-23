import re
import sqlite3
from collections import Counter
from contextlib import closing

import pytest
from driver import rolled_back
from test_datum_verification import apply_to

from hermes_upgrade.engine.api import StoreLineage, UpgradeError, VerificationError


def project(root, mode, before, change, old, new, *, error=None, lineage=(), checks=None):
    path = root / 'store'
    control = root / 'control'
    for dest in (path, control):
        with closing(sqlite3.connect(dest, autocommit=True)) as db:
            assert db.execute('PRAGMA journal_mode=' + mode).fetchone() == (mode.lower(),)
            db.executescript(before)
    with closing(sqlite3.connect(control, autocommit=True)) as db:
        prior = db.execute('PRAGMA foreign_key_check').fetchall()
        credit = Counter(db.execute(old))
        db.executescript(change)
        final = db.execute('PRAGMA foreign_key_check').fetchall()
        assert bool(Counter(db.execute(new)) - credit) == bool(error)
        if checks is not None:
            assert (len(prior), len(final)) == checks

    def apply(c):
        c.home.store('store', lineage=lineage).executescript(change)

    if error:
        original = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
        with rolled_back(VerificationError, match=re.escape(error)):
            apply_to(root, apply)
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == original
    else:
        apply_to(root, apply)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('PRAGMA foreign_key_check').fetchall() == final


@pytest.fixture(params=['WAL', 'DELETE'])
def mode(request):
    return request.param


ABSENT = 'SELECT k FROM c WHERE k IS NOT NULL'
UNMATCHED = 'SELECT c.k FROM c WHERE c.k IS NOT NULL AND NOT EXISTS (SELECT 1 FROM p WHERE p.id = +c.k)'
CHILD = 'CREATE TABLE c(k REFERENCES p(id)); INSERT INTO c VALUES(9);'
PARENT = 'CREATE TABLE p(id INTEGER PRIMARY KEY);'


def test_referenced_appears_existing_declaration(tmp_path, mode):
    project(tmp_path, mode, CHILD, PARENT, ABSENT, UNMATCHED, checks=(1, 1))


def test_referenced_disappears_existing_unmatched(tmp_path, mode):
    project(tmp_path, mode, PARENT + CHILD, 'DROP TABLE p', UNMATCHED, ABSENT, checks=(1, 1))


def test_referenced_stays_absent(tmp_path, mode):
    project(tmp_path, mode, CHILD, 'ALTER TABLE c ADD COLUMN extra', ABSENT, ABSENT, checks=(1, 1))


def test_dropping_previously_matching_parent_refuses(tmp_path, mode):
    project(tmp_path, mode, PARENT + CHILD + 'INSERT INTO p VALUES(9);', 'DROP TABLE p', UNMATCHED, ABSENT,
            error='new foreign key violation ("c" -> "p"): referenced table absent', checks=(0, 1))


FIRST = 'ALTER TABLE c RENAME TO temp_c; CREATE TABLE c(k REFERENCES p(id)); '
FIRST += 'INSERT INTO c SELECT k FROM temp_c; DROP TABLE temp_c;'
NO_FK = 'CREATE TABLE c(k); INSERT INTO c VALUES(9);'


def test_first_declaration_projects_existing_rows(tmp_path, mode):
    project(tmp_path, mode, PARENT + NO_FK, FIRST, UNMATCHED, UNMATCHED, checks=(0, 1))


def test_first_declaration_projects_absent_referenced_table(tmp_path, mode):
    project(tmp_path, mode, NO_FK, PARENT + FIRST, ABSENT, UNMATCHED, checks=(0, 1))


def test_changed_column_order_cannot_transfer_tolerance(tmp_path, mode):
    before = ('CREATE TABLE p(x,y,PRIMARY KEY(x,y)); INSERT INTO p VALUES(1,2); '
              'CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p(x,y)); INSERT INTO c VALUES(1,2),(2,1);')
    change = ('ALTER TABLE c RENAME TO old; CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p(y,x)); '
              'INSERT INTO c SELECT a,b FROM old; DROP TABLE old;')
    final_mapping = 'SELECT a,b FROM c WHERE NOT EXISTS (SELECT 1 FROM p WHERE p.y = +c.a AND p.x = +c.b)'
    original_mapping = final_mapping.replace("p.y = +c.a AND p.x = +c.b", "p.x = +c.a AND p.y = +c.b")
    credit = f"SELECT * FROM ({final_mapping}) INTERSECT SELECT * FROM ({original_mapping})"
    project(tmp_path, mode, before, change, credit, final_mapping,
            error='new foreign key violation ("c" -> "p")', checks=(1, 1))


def test_asymmetric_implicit_composite_key_detects_new_unmatched_row(tmp_path, mode):
    before = ('CREATE TABLE p(x,y,PRIMARY KEY(x,y)); INSERT INTO p VALUES(1,2); '
              'CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p); INSERT INTO c VALUES(1,2);')
    sql = 'SELECT a,b FROM c WHERE NOT EXISTS (SELECT 1 FROM p WHERE p.x = +c.a AND p.y = +c.b)'
    project(tmp_path, mode, before, 'DELETE FROM p;', sql, sql,
            error='new foreign key violation ("c" -> "p")', checks=(0, 1))


@pytest.mark.parametrize('lookalike', ['', 'CREATE TABLE "é"(k REFERENCES p);'])
def test_non_ascii_referencing_name_is_not_folded(tmp_path, mode, lookalike):
    before = PARENT + 'CREATE TABLE "É"(k REFERENCES p);' + lookalike
    sql = 'SELECT k FROM "É" WHERE NOT EXISTS (SELECT 1 FROM p WHERE p.id = +"É".k)'
    project(tmp_path, mode, before, 'INSERT INTO "É" VALUES(9);', sql, sql,
            error='new foreign key violation ("É" -> "p")', checks=(0, 1))


def test_non_ascii_referenced_name_can_be_declared(tmp_path, mode):
    before = 'CREATE TABLE "É"(id INTEGER PRIMARY KEY); CREATE TABLE c(k REFERENCES "É");'
    before += 'INSERT INTO c VALUES(9);'
    old = 'SELECT k FROM c WHERE NOT EXISTS (SELECT 1 FROM "É" WHERE id = +c.k)'
    new = 'SELECT k FROM c WHERE NOT EXISTS (SELECT 1 FROM "Ö" WHERE id = +c.k)'
    project(tmp_path, mode, before, 'ALTER TABLE "É" RENAME TO "Ö"', old, new,
            lineage=(StoreLineage('É', 'Ö'),), checks=(1, 1))


def test_ascii_folding_with_quoted_schema_identifiers(tmp_path, mode):
    before = ('CREATE TABLE "P ""Q"("ID X" PRIMARY KEY); '
              'CREATE TABLE "C X"("K ""Z" REFERENCES "p ""q"("id x")); INSERT INTO "C X" VALUES(9);')
    old = 'SELECT "K ""Z" FROM "C X" WHERE NOT EXISTS (SELECT 1 FROM "P ""Q" WHERE "ID X" = +"K ""Z")'
    new = old.replace('C X', 'New C')
    project(tmp_path, mode, before, 'ALTER TABLE "C X" RENAME TO "New C";', old, new,
            lineage=(StoreLineage('c x', 'NEW c'),), checks=(1, 1))


def test_clean_rename_needs_no_lineage(tmp_path, mode):
    project(tmp_path, mode, PARENT + CHILD + 'INSERT INTO p VALUES(9);', 'ALTER TABLE c RENAME TO d',
            UNMATCHED, UNMATCHED.replace('c.', 'd.').replace('FROM c', 'FROM d'), checks=(0, 0))


@pytest.mark.parametrize('entries', [
    (StoreLineage('missing', 'c'),), (StoreLineage('c', 'missing'),),
    (StoreLineage('c', 'c', (('missing', 'k'),)),),
    (StoreLineage('c', 'a'), StoreLineage('C', 'b')),
    (StoreLineage('a', 'c'), StoreLineage('b', 'C')),
])
def test_bad_lineage_refused_even_when_final_check_empty(tmp_path, mode, entries):
    path = tmp_path / 'store'
    nonidentity = any(entry.after in {'a', 'b'} for entry in entries)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript('CREATE TABLE c(k);' if nonidentity else
                         'CREATE TABLE c(k); CREATE TABLE a(k); CREATE TABLE b(k);')
        assert not db.execute('PRAGMA foreign_key_check').fetchall()

    def apply(c):
        db = c.home.store('store', lineage=entries)
        if nonidentity:
            db.executescript('DROP TABLE c; CREATE TABLE a(k); CREATE TABLE b(k);')
        else:
            db.execute('INSERT INTO c VALUES(1)')
        assert not db.execute('PRAGMA foreign_key_check').fetchall()

    with rolled_back(VerificationError, match='lineage'):
        apply_to(tmp_path, apply)


def test_reopening_with_different_lineage_refuses(tmp_path, mode):
    with closing(sqlite3.connect(tmp_path / 'store', autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.execute('CREATE TABLE c(k)')

    def apply(c):
        db = c.home.store('store', lineage=(StoreLineage('c', 'd'),))
        db.execute('ALTER TABLE c RENAME TO e')
        c.home.store('store', lineage=(StoreLineage('c', 'e'),))

    with rolled_back(UpgradeError, match='conflicting SQLite lineage'):
        apply_to(tmp_path, apply)


def test_duplicate_final_constraints_do_not_change_row_budget(tmp_path, mode):
    before = PARENT + CHILD
    duplicate = FIRST.replace('k REFERENCES p(id)', 'k REFERENCES p(id), FOREIGN KEY(k) REFERENCES p(id)')
    project(tmp_path, mode, before, duplicate, UNMATCHED, UNMATCHED, checks=(1, 2))


def test_duplicate_prior_constraints_do_not_multiply_row_budget(tmp_path, mode):
    before = PARENT + CHILD.replace('k REFERENCES p(id)',
                                    'k REFERENCES p(id), FOREIGN KEY(k) REFERENCES p(id)')
    project(tmp_path, mode, before, FIRST + 'INSERT INTO c VALUES(9);', UNMATCHED, UNMATCHED,
            error='new foreign key violation ("c" -> "p")', checks=(2, 2))
