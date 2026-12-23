"""A directory rename sees its subtree as earlier operations of the same pair left it."""

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run


def _run(root, apply):
    m = Migration('a', 'b', (Step('ops', 'ops', 'root', lambda c: True, apply),))
    return run(discover(root), (m,), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('depth', ['a/c', 'a/b/c'])
def test_move_after_removing_a_subdirectory(tmp_path, depth):
    (tmp_path / depth).mkdir(parents=True)
    (tmp_path / depth / 'f').write_text('x')
    (tmp_path / 'a/keep').write_text('k')

    def apply(c):
        c.home.remove(depth)
        c.home.move('a', 'moved/a')

    _run(tmp_path, apply)
    assert not (tmp_path / 'a').exists()
    assert (tmp_path / 'moved/a/keep').read_text() == 'k'
    assert not (tmp_path / 'moved' / depth).exists()


def test_move_after_moving_a_subdirectory_inside(tmp_path):
    (tmp_path / 'a/b/c').mkdir(parents=True)
    (tmp_path / 'a/b/c/f').write_text('x')

    def apply(c):
        c.home.move('a/b/c', 'a/d/c')
        c.home.move('a', 'z')

    _run(tmp_path, apply)
    assert (tmp_path / 'z/d/c/f').read_text() == 'x' and not (tmp_path / 'z/b/c').exists()


def test_unreadable_entry_removed_before_the_move_does_not_block_it(tmp_path):
    require(tmp_path, 'modes')
    (tmp_path / 'a').mkdir()
    secret = tmp_path / 'a/unreadable'
    secret.write_text('x')
    secret.chmod(0)
    (tmp_path / 'a/keep').write_text('k')

    def apply(c):
        c.home.remove('a/unreadable')
        c.home.move('a', 'z')

    try:
        _run(tmp_path, apply)
    finally:
        for p in tmp_path.rglob('unreadable'):
            p.chmod(0o600)
    assert (tmp_path / 'z/keep').read_text() == 'k' and not (tmp_path / 'z/unreadable').exists()


def test_unreadable_entry_still_in_the_moved_subtree_is_refused(tmp_path):
    require(tmp_path, 'modes')
    (tmp_path / 'a/b').mkdir(parents=True)
    blocked = tmp_path / 'a/b'
    blocked.chmod(0o300)

    def apply(c):
        c.home.write_bytes('a/new', b'n')
        c.home.move('a', 'z')

    try:
        with pytest.raises(MigrationRolledBackError, match='cannot access commit directory'):
            _run(tmp_path, apply)
    finally:
        blocked.chmod(0o700)
    assert blocked.is_dir() and not (tmp_path / 'z').exists()
