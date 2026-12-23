import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from driver import Reporter, require, rolled_back

from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import CommitAccessError, Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal, Journal
from hermes_upgrade.engine.runner import RecoveryRequiredError, recover, rollback, run

BOARD = 'kanban/boards/a'
STORE = BOARD + '/kanban.db'
SIBLING = 'kanban/boards/z/published'


def migrate(root, action):
    m = Migration('a', 'b', (Step('board', 'board', 'root', lambda c: True, action),))
    run(discover(root), (m,), reporter=Reporter(), evidence=None)


def seed(root):
    path = root / STORE
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('CREATE TABLE board(task)')
    path.parent.chmod(0o500)
    if os.access(path.parent, os.W_OK):
        path.parent.chmod(0o700)
        pytest.skip('requires mode enforcement for the effective user')
    return path


def upgrade(root):
    def apply(c):
        c.home.chmod(BOARD, 0o700)
        c.home.store(STORE).execute('INSERT INTO board VALUES (1)')
        c.home.write_bytes(SIBLING, b'published')

    migrate(root, apply)


def test_inverse_grant_does_not_change_substituted_directory(tmp_path):
    require(tmp_path, 'modes')
    path = seed(tmp_path).parent
    original = path.with_name('original')
    child = subprocess.run([sys.executable, __file__, tmp_path, 'before-backup'],
                           capture_output=True, check=False)
    assert child.returncode == 70, child.stderr
    path.rename(original)
    path.mkdir(mode=0o700)
    with pytest.raises(RecoveryRequiredError, match='changed chmod target') as caught:
        recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert isinstance(caught.value.__cause__, UpgradeError)
    assert path.stat().st_mode & 0o777 == original.stat().st_mode & 0o777 == 0o700


def test_grant_read_access_before_an_operation_that_syncs_directory(tmp_path):
    require(tmp_path, 'modes')
    target = tmp_path / 'target'
    target.mkdir()
    target.chmod(0o300)

    def apply(c):
        c.home.chmod('target', 0o700)
        c.home.write_bytes('target/data', b'new')

    try:
        migrate(tmp_path, apply)
        assert (target / 'data').read_bytes() == b'new'
        rollback(discover(tmp_path), reporter=Reporter())
        assert target.stat().st_mode & 0o777 == 0o300
        assert not (target / 'data').exists()
    finally:
        target.chmod(0o700)


def test_nested_mixed_grant_lists_the_initial_subtree_under_a_temporary_grant(tmp_path):
    # The unlistable child is imaged under a journaled temporary grant (StampGrants), not refused.
    require(tmp_path, 'modes')
    parent = tmp_path / 'parent'
    child = parent / 'child'
    child.mkdir(parents=True)
    (child / 'kept').write_bytes(b'kept')
    parent.chmod(0o500)
    child.chmod(0o100)

    def apply(c):
        c.home.chmod('parent', 0o700)
        c.home.chmod('parent/child', 0o300)
        c.home.write_bytes('parent/child/data', b'new')

    try:
        migrate(tmp_path, apply)
        assert child.stat().st_mode & 0o777 == 0o300
        assert (child / 'data').read_bytes() == b'new'
        rollback(discover(tmp_path), reporter=Reporter())
        assert child.stat().st_mode & 0o777 == 0o100
        assert parent.stat().st_mode & 0o777 == 0o500
        assert not (child / 'data').exists()
        assert (child / 'kept').read_bytes() == b'kept'
    finally:
        parent.chmod(0o700)
        child.chmod(0o700)


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('cut', [None, 'before-grant', 'after-grant', 'before-backup', 'after-backup',
                                 'before-install', 'after-install', 'before-sibling', 'after-sibling'])
def test_owned_board_grant_precedes_publish(tmp_path, cut, undo):
    require(tmp_path, 'modes')
    path = seed(tmp_path)
    original = path.read_bytes(), path.stat().st_ino
    try:
        if cut is None:
            upgrade(tmp_path)
        else:
            args = [sys.executable, __file__, tmp_path, cut]
            result = subprocess.run(args, capture_output=True, check=False)
            assert result.returncode == 70, result.stderr
            recover(discover(tmp_path), rollback=undo, reporter=Reporter())
        if cut is None or not undo:
            assert path.parent.stat().st_mode & 0o777 == 0o700
            with closing(sqlite3.connect(path)) as db:
                assert db.execute('SELECT task FROM board').fetchall() == [(1,)]
            assert (tmp_path / SIBLING).read_bytes() == b'published'
            rollback(discover(tmp_path), reporter=Reporter())
        assert path.parent.stat().st_mode & 0o777 == 0o500
        assert (path.read_bytes(), path.stat().st_ino) == original
        assert not (tmp_path / SIBLING).exists()
    finally:
        path.parent.chmod(0o700)


@pytest.mark.parametrize('mode', [0o500, 0o600])
def test_unusable_parent_refuses_before_intent(tmp_path, mode):
    require(tmp_path, 'modes')
    path = seed(tmp_path)
    before = path.read_bytes()

    def apply(c):
        c.home.write_bytes(STORE, b'new bytes')
        path.parent.chmod(mode)

    try:
        # Restore write permission only for staging in the no-search fixture;
        # the parent is inaccessible when the commit plan is checked.
        if mode == 0o600:
            path.parent.chmod(0o700)
        with rolled_back(CommitAccessError, match=BOARD):
            migrate(tmp_path, apply)
        path.parent.chmod(0o700)
        assert path.read_bytes() == before
        records = Journal(tmp_path / '.upgrade/journal.jsonl').records
        assert not any(row['type'] == 'COMMIT_INTENT' for row in records)
    finally:
        path.parent.chmod(0o700)


def test_backup_parent_checked_before_intent(tmp_path):
    require(tmp_path, 'modes')
    path = seed(tmp_path)
    path.parent.chmod(0o700)
    before = path.read_bytes()
    blocked = None

    def apply(c):
        nonlocal blocked
        stage = c.home.writable(STORE)
        stage.write_bytes(b'changed')
        base = next(parent for parent in stage.parents if parent.name.startswith('txn-'))
        blocked = base / 'backup'
        blocked.mkdir(mode=0o500)

    try:
        with rolled_back(CommitAccessError, match='backup'):
            migrate(tmp_path, apply)
        assert path.read_bytes() == before
        assert not any(row['type'] == 'COMMIT_INTENT'
                       for row in Journal(tmp_path / '.upgrade/journal.jsonl').records)
    finally:
        if blocked and blocked.is_dir():
            blocked.chmod(0o700)


def test_staging_parent_checked_before_intent(tmp_path):
    require(tmp_path, 'modes')
    original = tmp_path / 'original'
    original.write_bytes(b'old')

    def apply(c):
        stage = c.home.writable('original')
        stage.write_bytes(b'new')
        stage.parent.chmod(0o500)

    with rolled_back(CommitAccessError, match='stage'):
        migrate(tmp_path, apply)
    assert original.read_bytes() == b'old'
    assert not any(row['type'] == 'COMMIT_INTENT'
                   for row in Journal(tmp_path / '.upgrade/journal.jsonl').records)


def test_grant_acknowledged_only_after_mode_changes(tmp_path, monkeypatch):
    require(tmp_path, 'modes')
    seed(tmp_path)
    change = txn.chmod_durable

    def ignored(path, mode):
        if path != tmp_path / BOARD:
            change(path, mode)

    monkeypatch.setattr(txn, 'chmod_durable', ignored)
    try:
        with pytest.raises(RecoveryRequiredError, match='directory grant did not take effect'):
            upgrade(tmp_path)
        rows = Journal(tmp_path / '.upgrade/journal.jsonl').records
        assert rows[-1]['type'] == 'COMMIT_INTENT'
        assert not (tmp_path / SIBLING).exists()
        recover(discover(tmp_path), rollback=True, reporter=Reporter())
    finally:
        (tmp_path / BOARD).chmod(0o700)


def test_nested_restrictions_publish_from_inside_out(tmp_path):
    require(tmp_path, 'modes')
    outer = tmp_path / 'outer'
    inner = outer / 'inner'
    inner.mkdir(parents=True)
    (inner / 'datum').write_bytes(b'old')

    def apply(c):
        c.home.chmod('outer', 0)
        c.home.chmod('outer/inner', 0)

    try:
        migrate(tmp_path, apply)
        assert outer.stat().st_mode & 0o777 == 0
        rollback(discover(tmp_path), reporter=Reporter())
        assert (inner / 'datum').read_bytes() == b'old'
    finally:
        outer.chmod(0o700)


def test_grant_on_directory_owned_by_another_user_refuses_before_intent(tmp_path, monkeypatch):
    require(tmp_path, 'modes')
    expect = tmp_path / 'foreign'
    expect.mkdir(mode=0o500)
    original = Path.lstat

    def foreign_owner(path):
        info = original(path)
        if path != expect:
            return info
        return SimpleNamespace(**{key: getattr(info, key) for key in dir(info)
                                  if key.startswith('st_') and key != 'st_uid'},
                               st_uid=os.geteuid() + 1)

    monkeypatch.setattr(Path, 'lstat', foreign_owner)
    try:
        with rolled_back(CommitAccessError, match='cannot grant directory permissions'):
            migrate(tmp_path, lambda c: c.home.chmod('foreign', 0o700))
        assert expect.stat().st_mode & 0o777 == 0o500
        assert not any(row['type'] == 'COMMIT_INTENT'
                       for row in Journal(tmp_path / '.upgrade/journal.jsonl').records)
    finally:
        expect.chmod(0o700)


def test_projected_mode_must_grant_directory_write(tmp_path):
    require(tmp_path, 'modes')
    directory = tmp_path / 'restricted'
    directory.mkdir()
    directory.chmod(0o100)

    def apply(c):
        c.home.chmod('restricted', 0o500)
        c.home.write_bytes('restricted/file', b'new')

    try:
        with rolled_back(CommitAccessError, match='restricted'):
            migrate(tmp_path, apply)
        assert not (directory / 'file').exists()
    finally:
        directory.chmod(0o700)


def test_unwritable_home_refuses_created_workspace(tmp_path):
    require(tmp_path, 'modes')
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(CommitAccessError, match=r'\.upgrade'):
            migrate(tmp_path, lambda c: None)
        assert not (tmp_path / '.upgrade').exists()
    finally:
        tmp_path.chmod(0o700)


def test_move_from_unsearchable_parent_runs_under_its_search_grant(tmp_path):
    # The chmod gives owner search live (SEARCH_GRANT), as the release does before it looks inside.
    require(tmp_path, 'modes')
    directory = tmp_path / 'locked'
    directory.mkdir()
    (directory / 'item').write_bytes(b'old')
    directory.chmod(0)

    def apply(c):
        c.home.chmod('locked', 0o700)
        c.home.move('locked/item', 'away')

    try:
        migrate(tmp_path, apply)
        assert directory.stat().st_mode & 0o777 == 0o700
        assert (tmp_path / 'away').read_bytes() == b'old'
        rollback(discover(tmp_path), reporter=Reporter())
        assert directory.stat().st_mode & 0o777 == 0
        assert not (tmp_path / 'away').exists()
        directory.chmod(0o700)
        assert (directory / 'item').read_bytes() == b'old'
    finally:
        directory.chmod(0o700)


def test_readonly_parent_refuses_link_replacement_before_intent(tmp_path):
    require(tmp_path, 'modes')
    require(tmp_path, 'symlinks')
    parent = tmp_path / 'locked'
    parent.mkdir()
    target = tmp_path / 'target'
    target.write_bytes(b'keep')
    leaf = parent / 'leaf'
    leaf.symlink_to('../target')
    before = leaf.lstat()
    parent.chmod(0o500)

    def apply(c):
        c.home.remove('locked/leaf')
        c.home.create('locked/leaf', follow_symlinks=False).write_bytes(b'new')

    try:
        if os.access(parent, os.W_OK):
            pytest.skip('requires mode enforcement for the effective user')
        with rolled_back(CommitAccessError, match='locked'):
            migrate(tmp_path, apply)
        assert leaf.is_symlink() and leaf.lstat().st_ino == before.st_ino
        assert target.read_bytes() == b'keep'
        assert not any(row['type'] == 'COMMIT_INTENT'
                       for row in Journal(tmp_path / '.upgrade/journal.jsonl').records)
    finally:
        parent.chmod(0o700)


def test_mixed_change_grants_write_then_removes_search(tmp_path):
    require(tmp_path, 'modes')
    path = seed(tmp_path)
    before = path.read_bytes(), path.stat().st_ino

    def apply(c):
        c.home.chmod(BOARD, 0o600)
        c.home.write_bytes(STORE, b'new bytes')

    try:
        migrate(tmp_path, apply)
        assert path.parent.stat().st_mode & 0o777 == 0o600
        rollback(discover(tmp_path), reporter=Reporter())
        assert path.parent.stat().st_mode & 0o777 == 0o500
        assert (path.read_bytes(), path.stat().st_ino) == before
    finally:
        path.parent.chmod(0o700)


def test_replay_checks_acknowledged_grant_before_rename(tmp_path):
    require(tmp_path, 'modes')
    path = seed(tmp_path)
    before = path.read_bytes(), path.stat().st_ino
    result = subprocess.run([sys.executable, __file__, tmp_path, 'before-backup'],
                            capture_output=True, check=False)
    assert result.returncode == 70, result.stderr
    try:
        path.parent.chmod(0o750)  # Still writable, but not the acknowledged mode.
        with pytest.raises(UpgradeError, match='changed directory grant'):
            recover(discover(tmp_path), rollback=False, reporter=Reporter())
        assert (path.read_bytes(), path.stat().st_ino) == before
        path.parent.chmod(0o700)
        recover(discover(tmp_path), rollback=True, reporter=Reporter())
        assert path.parent.stat().st_mode & 0o777 == 0o500
    finally:
        path.parent.chmod(0o700)


def worker(root, cut):
    if cut == 'moved-implicit-parent':
        def apply(c):
            h = c.home
            h.move('original', 'outer/implicit/leaf')
            h.move('outer/implicit', 'elsewhere/moved')
            h.write_bytes('elsewhere/moved/leaf', b'new')

        os.environ['HERMES_UPGRADE_CRASH_IN_OP'] = '2'
        migrate(root, apply)
        return
    if cut == 'legacy':
        # A restriction uses exactly the old CHMOD wire shape, without `grant`.
        def apply(c):
            c.home.write_bytes('marker', b'new')
            c.home.chmod(BOARD, 0o500)

        os.environ['HERMES_UPGRADE_CRASH_IN_OP'] = '1'
        migrate(root, apply)
        return
    timing, boundary = cut.split('-', 1)

    def inject(original, match):
        def wrapped(*args):
            if match(*args) and timing == 'before':
                os._exit(70)
            result = original(*args)
            if match(*args) and timing == 'after':
                os._exit(70)
            return result
        return wrapped

    if boundary == 'grant':
        txn.chmod_durable = inject(txn.chmod_durable, lambda path, mode: path == root / BOARD)
    else:
        def selected(src, dst):
            return {'backup': src == root / STORE, 'install': dst == root / STORE,
                    'sibling': dst == root / SIBLING}[boundary]
        txn.replace = inject(txn.replace, selected)
    upgrade(root)


@pytest.mark.parametrize('undo', [False, True])
def test_replace_inside_moved_implicit_parent(tmp_path, undo):
    source = tmp_path / 'original'
    source.write_bytes(b'old')
    args = [sys.executable, __file__, tmp_path, 'moved-implicit-parent']
    crashed = subprocess.run(args, capture_output=True, check=False)
    assert crashed.returncode == 70, crashed.stderr
    inst = discover(tmp_path)
    recover(inst, rollback=undo, reporter=Reporter())
    if not undo:
        assert (tmp_path / 'elsewhere/moved/leaf').read_bytes() == b'new'
        rollback(inst, reporter=Reporter())
    assert source.read_bytes() == b'old'
    assert not (tmp_path / 'outer').exists()
    assert not (tmp_path / 'elsewhere').exists()


@pytest.mark.parametrize('undo', [False, True])
def test_recovers_old_chmod_intent(tmp_path, undo):
    require(tmp_path, 'modes')
    board = tmp_path / BOARD
    board.mkdir(parents=True, mode=0o700)
    args = [sys.executable, __file__, tmp_path, 'legacy']
    result = subprocess.run(args, capture_output=True, check=False)
    assert result.returncode == 70, result.stderr
    try:
        records = Journal(tmp_path / '.upgrade/journal.jsonl').records
        ops = next(row['data']['operations'] for row in records if row['type'] == 'COMMIT_INTENT')
        assert [op['kind'] for op in ops] == ['CREATE', 'CHMOD']
        assert 'grant' not in ops[-1]
        assert board.stat().st_mode & 0o777 == 0o500
        recover(discover(tmp_path), rollback=undo, reporter=Reporter())
        assert board.stat().st_mode & 0o777 == (0o700 if undo else 0o500)
        assert (tmp_path / 'marker').exists() != undo
    finally:
        board.chmod(0o700)


def test_acknowledged_legacy_chmod_is_a_final_mode_not_a_grant(tmp_path):
    require(tmp_path, 'modes')
    board = tmp_path / BOARD
    board.mkdir(parents=True, mode=0o700)
    args = [sys.executable, __file__, tmp_path, 'legacy']
    stopped = subprocess.run(args, capture_output=True, check=False)
    assert stopped.returncode == 70, stopped.stderr

    # A legacy restriction is checked as a final mode, not a transient grant.
    log = InstallationJournal(tmp_path)
    log.append(log.records[-1]['txn'], 'OP_DONE', {'index': 1})
    board.chmod(0o750)
    with pytest.raises(RecoveryRequiredError, match='installed mode changed'):
        recover(discover(tmp_path), rollback=False, reporter=Reporter())


def test_legacy_restriction_not_used_as_replay_grant(tmp_path):
    require(tmp_path, 'modes')
    path = seed(tmp_path).parent
    child = subprocess.run([sys.executable, __file__, tmp_path, 'before-backup'],
                           capture_output=True, check=False)
    assert child.returncode == 70, child.stderr
    journal_path = tmp_path / '.upgrade/journal.jsonl'
    rows = Journal(journal_path).records
    journal_path.unlink()
    log = Journal(journal_path)
    for row in rows:
        if row['type'] == 'COMMIT_INTENT':
            row['data']['operations'][0].pop('grant')
        log.append(row['txn'], row['type'], row['data'])
    path.chmod(0o750)  # Still permits the pending file replacement.
    try:
        with pytest.raises(RecoveryRequiredError, match='installed mode changed'):
            recover(discover(tmp_path), rollback=False, reporter=Reporter())
        assert (tmp_path / SIBLING).exists()
    finally:
        path.chmod(0o700)


if __name__ == '__main__':
    worker(Path(sys.argv[1]), sys.argv[2])
