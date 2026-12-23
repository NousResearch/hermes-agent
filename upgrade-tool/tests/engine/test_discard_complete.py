import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, supports
from test_family_regression import migrate

from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover


def stage(root, operation, sibling):
    def apply(c):
        h = c.home
        if sibling:
            h.write_bytes('sibling', b'staged earlier')
        operations = {
            'write': lambda: h.write_bytes('entry', b'new'),
            'create': lambda: h.write_bytes('entry', b'new'),
            'delete': lambda: h.remove('entry'),
            'move-away': lambda: h.move('entry', 'moved'),
            'move-onto': lambda: h.move('source', 'entry'),
            'mode': lambda: h.chmod('entry', 0o600),
            'mode-write': lambda: (h.chmod('entry', 0o600), h.write_bytes('entry', b'new')),
            'metadata': lambda: h.copy('source', 'entry', preserve_metadata=True),
            'recursive': lambda: (h.remove('entry/old'), h.mkdir('entry/new'),
                                  h.write_bytes('entry/new/child', b'new')),
            'link': lambda: (h.remove('entry'), h.create('entry', follow_symlinks=False).write_bytes(b'new')),
        }
        operations[operation]()
        h.discard('entry')
        h.write_bytes('marker', b'commit')

    migrate(root, apply)


def image(path):
    info = path.lstat()
    payload = (os.readlink(path) if path.is_symlink() else None if path.is_dir()  # noqa: PTH115
               else path.read_bytes())
    return info.st_ino, info.st_mode, info.st_mtime_ns, payload


@pytest.mark.parametrize('operation', ['write', 'create', 'delete', 'move-away', 'move-onto', 'mode',
                                       'mode-write', 'metadata', 'recursive', 'link'])
@pytest.mark.parametrize('sibling', [False, True])
def test_discard_restores_original_through_recovery(tmp_path, operation, sibling):
    entry = tmp_path / 'entry'
    source = tmp_path / 'source'
    source.write_bytes(b'source')
    if operation == 'recursive':
        entry.mkdir()
        (entry / 'old').write_bytes(b'old')
    elif operation == 'link':
        if not supports(tmp_path, 'symlinks'):
            pytest.skip('requires links')
        entry.symlink_to('./source')
    elif operation not in ('create', 'move-onto', 'metadata'):
        entry.write_bytes(b'old')
        entry.chmod(0o644)
    observed = [source, entry, entry / 'old', entry / 'new', tmp_path / 'moved']
    before = {p: image(p) for p in observed if p.exists(follow_symlinks=False)}
    crash = subprocess.run([sys.executable, __file__, tmp_path, operation, str(sibling)],
                           env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': '0'},
                           capture_output=True, check=False)
    assert crash.returncode == 70, crash.stderr
    recover(discover(tmp_path), rollback=False, reporter=Reporter())
    after = {p: image(p) for p in observed if p.exists(follow_symlinks=False)}
    assert after == before
    assert (tmp_path / 'marker').read_bytes() == b'commit'
    assert (tmp_path / 'sibling').exists() == sibling


def test_discard_refuses_crossing_move_with_dependent_destination(tmp_path):
    original = tmp_path / 'entry'
    original.write_bytes(b'old')

    def apply(c):
        h = c.home
        h.move('entry', 'moved')
        h.write_bytes('moved', b'new')
        with pytest.raises(api.DiscardError) as caught:
            h.discard('entry')
        assert (caught.value.path, caught.value.reason) == ('entry', 'dependent-operation')

    with pytest.raises(MigrationRolledBackError) as caught:
        migrate(tmp_path, apply)
    assert isinstance(caught.value.cause, api.DiscardError)
    assert original.read_bytes() == b'old' and not (tmp_path / 'moved').exists()


def test_discard_refuses_child_of_moved_directory(tmp_path):
    (tmp_path / 'entry').mkdir()
    (tmp_path / 'entry/child').write_bytes(b'old')

    def apply(c):
        c.home.move('entry', 'moved')
        c.home.discard('moved/child')

    with pytest.raises(MigrationRolledBackError) as caught:
        migrate(tmp_path, apply)
    assert isinstance(caught.value.cause, api.DiscardError)
    assert caught.value.cause.path == 'moved/child'
    assert not (tmp_path / 'moved').exists()


@pytest.mark.parametrize('name', ['db', 'moved'])
def test_discard_raw_family_move_as_one_edit(tmp_path, name):
    paths = [tmp_path / member for member in ('db', 'db-wal', 'db-journal')]
    for path in paths:
        path.write_bytes(path.name.encode())
    before = [image(p) for p in paths]

    def apply(c):
        c.home.move_store_raw('db', 'moved', companions={'-wal': 'detached', '-journal': None})
        c.home.discard(name)
        c.home.write_bytes('kept', b'new')

    migrate(tmp_path, apply)
    assert [image(p) for p in paths] == before
    assert not (tmp_path / 'moved').exists() and not (tmp_path / 'detached').exists()
    assert (tmp_path / 'kept').read_bytes() == b'new'


if __name__ == '__main__':
    stage(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == 'True')
