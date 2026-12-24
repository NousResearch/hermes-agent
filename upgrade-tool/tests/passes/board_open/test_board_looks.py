"""The backup digest and prune victims are looked up for a damaged board only; a failed look is unknown."""

import errno
import hashlib
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from test_board_open import migrate
from test_second_review import broken, named, snap, sql

from hermes_upgrade.engine.home import View
from hermes_upgrade.engine.runner import MigrationRolledBackError
from hermes_upgrade.passes import board_open, board_open_memory

FAULTS = [errno.EACCES, errno.EIO, errno.ELOOP]


def fail_view(monkeypatch, method, matches, code=errno.EIO):
    original, hits = getattr(View, method), []

    def fail(view, rel, *args, **kwargs):
        if matches(rel):
            hits.append(rel)
            raise OSError(code, 'injected failure')
        return original(view, rel, *args, **kwargs)

    monkeypatch.setattr(View, method, fail)
    return hits


def tables(path):
    with closing(sqlite3.connect(path)) as db:
        return {name for name, in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}


@pytest.fixture
def boards(tmp_path):
    """A damaged default board beside a healthy named one, with more old backups than retention keeps."""
    damaged, healthy = tmp_path / 'kanban.db', named(tmp_path, 'healthy')
    broken(damaged)
    sql(healthy, 'CREATE TABLE retained(n)')
    for i in range(12):
        (tmp_path / f'kanban.db.corrupt.{i:016x}.bak').write_bytes(b'old')
    return tmp_path, damaged, healthy


def backups(root):
    return {p.name for p in root.glob('kanban.db.corrupt.*')}


def unrepairable(monkeypatch):
    def fail(*args):
        raise sqlite3.OperationalError('reindex failed')

    monkeypatch.setattr(board_open, 'repair_indexes', fail)


@pytest.mark.parametrize('code', FAULTS)
def test_healthy_board_needs_no_backup_lookup(tmp_path, monkeypatch, code):
    board = tmp_path / 'kanban.db'
    sql(board, 'CREATE TABLE retained(n)')
    hits = [fail_view(monkeypatch, 'store_digest', lambda rel: True, code),
            fail_view(monkeypatch, 'glob', lambda rel: '.corrupt.' in rel, code)]
    assert migrate(tmp_path, '0.21.5') == (False, ())
    assert hits == [[], []] and {'retained', 'tasks'} <= tables(board)


@pytest.mark.parametrize('code', FAULTS)
def test_failed_digest_claims_no_backup(boards, monkeypatch, code):
    root, damaged, healthy = boards
    unrepairable(monkeypatch)
    before, old = snap(damaged), backups(root)
    hits = fail_view(monkeypatch, 'store_digest', lambda rel: rel == 'kanban.db', code)
    owed = migrate(root, '1.0.2')[1]
    assert hits and [o.message.split(':')[0] for o in owed] == ['K12', 'K01']
    assert snap(damaged) == before and backups(root) == old
    assert 'none was written' in owed[0].message and not any('.bak' in o.message for o in owed)
    assert 'tasks' in tables(healthy)


@pytest.mark.parametrize('code', FAULTS)
def test_failed_listing_prunes_nothing_and_keeps_the_backup(boards, monkeypatch, code):
    root, damaged, healthy = boards
    unrepairable(monkeypatch)
    before, old = snap(damaged), backups(root)
    hits = fail_view(monkeypatch, 'glob', lambda rel: '.corrupt.' in rel, code)
    assert len(migrate(root, '1.0.2')[1]) == 1
    assert hits and snap(damaged) == before
    (new,) = backups(root) - old
    assert old < backups(root) and (root / new).read_bytes() == before[0]
    assert new.split('.')[3] == hashlib.sha256(before[0]).hexdigest()[:16]
    assert 'tasks' in tables(healthy)


def fail_staged_look(monkeypatch, where, code):
    """Fail only the look at the staged image or its name: the plan's own look succeeded."""
    hits, backup = [], board_open.backup_corrupt

    def refuse(*args, **kwargs):
        hits.append(where)
        raise OSError(code, 'injected failure')

    def second(member, planned):
        assert planned is not None
        with monkeypatch.context() as patched:
            if where == 'digest':
                patched.setattr(hashlib, 'file_digest', refuse)
            elif where == 'open':
                stage, original = member.home.writable(member.key), Path.open
                patched.setattr(Path, 'open', lambda path, *args, **kwargs: (
                    refuse() if path == stage else original(path, *args, **kwargs)))
            elif where == 'location':
                patched.setattr(board_open_memory, '_physical_key', refuse)
            else:
                patched.setattr(View, 'exists', refuse)
            return backup(member, planned)

    monkeypatch.setattr(board_open, 'backup_corrupt', second)
    return hits


@pytest.mark.parametrize('code', FAULTS, ids=errno.errorcode.get)
@pytest.mark.parametrize('where', ['digest', 'open', 'location', 'exists'])
def test_failed_second_look_is_no_backup_and_the_repair_goes_on(boards, monkeypatch, where, code):
    """R8-BOARD-LOOK-REHASH; v2026.8.13:hermes_cli/kanban_db.py:1986-1993,2174-2185."""
    root, damaged, healthy = boards
    old = {p: snap(p) for p in root.glob('kanban.db.corrupt.*')}
    hits = fail_staged_look(monkeypatch, where, code)
    (owed,) = migrate(root, '1.0.2')[1]
    assert hits and owed.message.startswith('K12: kanban.db: ') and 'none was written' in owed.message
    assert {p: snap(p) for p in root.glob('kanban.db.corrupt.*')} == old
    with closing(sqlite3.connect(damaged)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
    assert 'tasks' in tables(damaged) and 'tasks' in tables(healthy)


@pytest.mark.parametrize('code', FAULTS, ids=errno.errorcode.get)
def test_old_backup_that_cannot_be_looked_up_again_stays(boards, monkeypatch, code):
    # v2026.8.13:hermes_cli/kanban_db.py:1927-1941 prunes each entry as it can.
    root, damaged, healthy = boards
    old = backups(root)
    stuck = min(old)
    os.utime(root / stuck, ns=(0, 0))  # the oldest, also where the clock is too coarse to order the files
    hits = fail_view(monkeypatch, 'remove', lambda rel: rel == stuck, code)
    assert migrate(root, '1.0.2')[1] == ()
    kept = backups(root)
    assert hits and stuck in kept and len(kept - old) == 1 and len(kept) == 11
    assert 'tasks' in tables(damaged) and 'tasks' in tables(healthy)


@pytest.mark.parametrize('code', FAULTS, ids=errno.errorcode.get)
def test_failed_look_while_declaring_a_board_leaves_the_outcome_to_its_open(tmp_path, monkeypatch, code):
    board, healthy = tmp_path / 'kanban.db', named(tmp_path, 'healthy')
    for path in (board, healthy):
        sql(path, 'CREATE TABLE retained(n)')
    original, hits, declare = board_open.family_status, [], board_open._writes

    def status(ctx, home, key):
        if key == 'kanban.db' and sys._getframe(1).f_code is declare.__code__:
            hits.append(key)
            raise OSError(code, 'injected failure')
        return original(ctx, home, key)

    monkeypatch.setattr(board_open, 'family_status', status)
    assert migrate(tmp_path, '1.0.2')[1] == ()
    assert hits and 'tasks' in tables(board) and 'tasks' in tables(healthy)


def test_failed_backup_creation_is_fatal(boards, monkeypatch):
    root, damaged, healthy = boards
    unrepairable(monkeypatch)
    before, old = (snap(damaged), snap(healthy)), backups(root)
    hits = fail_view(monkeypatch, 'create', lambda rel: '.corrupt.' in rel, errno.ENOSPC)
    with pytest.raises(MigrationRolledBackError) as caught:
        migrate(root, '1.0.2')
    assert hits and caught.value.cause.errno == errno.ENOSPC
    assert (snap(damaged), snap(healthy)) == before and backups(root) == old


@pytest.mark.parametrize('code', FAULTS)
def test_board_whose_header_nobody_can_read_is_left_alone(tmp_path, monkeypatch, code):
    board, healthy = tmp_path / 'kanban.db', named(tmp_path, 'healthy')
    for path in (board, healthy):
        sql(path, 'CREATE TABLE retained(n)')
    before = snap(board)
    hits = fail_view(monkeypatch, 'read_prefix', lambda rel: rel == 'kanban.db', code)
    (owed,) = migrate(tmp_path, '1.0.2')[1]
    assert len(hits) == 1 and 'kanban.db: stored files could not be inspected' in owed.message
    assert snap(board) == before and 'tasks' in tables(healthy)
    assert not list(Path(tmp_path).glob('kanban.db.corrupt.*'))
