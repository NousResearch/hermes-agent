import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import RecoveryRequiredError, recover, rollback, run


@pytest.mark.parametrize('mode', [0o500, 0o400, 0])
@pytest.mark.parametrize('explicit_chmod', [False, True])
def test_restrictive_new_directory_is_sealed_after_children(tmp_path, mode, explicit_chmod):
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    root.mkdir()
    locked = root / 'locked'

    def apply(c):
        c.home.mkdir('locked', mode=0o700 if explicit_chmod else mode)
        if explicit_chmod:
            c.home.chmod('locked', mode)
        c.home.write_bytes('locked/child', b'bytes')

    inst = discover(root)
    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    try:
        run(inst, (m,), reporter=Reporter(), evidence=None)
        assert stat.S_IMODE(locked.stat().st_mode) == mode
        if mode & 0o100:
            assert (locked / 'child').read_bytes() == b'bytes'
        rollback(inst, reporter=Reporter())
        assert not locked.exists()
    finally:
        if locked.exists():
            locked.chmod(0o700)


def _attempt(root, command):
    inst = discover(root)
    if command.startswith('check-'):
        chmod = txn.chmod_durable

        def interrupted(path, mode):
            if command == 'check-after':
                chmod(path, mode)
            os._exit(70)

        txn.chmod_durable = interrupted
        rollback(inst, reporter=Reporter())
        return
    if command != 'run':
        recover(inst, rollback=command == 'abandon', reporter=Reporter())
        return

    def apply(c):
        c.home.mkdir('locked', mode=0)
        c.home.write_bytes('locked/child', b'bytes')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(inst, (m,), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('undo', [False, True])
def test_restrictive_chmod_crash_matrix(tmp_path, undo):
    require(tmp_path, 'modes')

    def trial(root, command, **hooks):
        result = subprocess.run([sys.executable, __file__, root, command], env=os.environ | hooks,
                                capture_output=True, check=False)
        assert result.returncode == (70 if hooks else 0), result.stderr

    gold = tmp_path / 'gold'
    gold.mkdir()
    trial(gold, 'run')
    log = Journal(gold / '.upgrade/journal.jsonl').records
    ops = next(r['data']['operations'] for r in log if r['type'] == 'COMMIT_INTENT')
    cuts = [(True, False, {'HERMES_UPGRADE_CRASH_IN_OP': str(i)}) for i in range(len(ops))]
    intent = committed = False
    for r in log:
        intent |= r['type'] == 'COMMIT_INTENT'
        committed |= r['type'] == 'TXN_COMMITTED'
        cuts.append((intent, committed, {'HERMES_UPGRADE_CRASH_AFTER': str(r['seq'])}))
    for i, (intent, committed, hooks) in enumerate(cuts):
        root = tmp_path / str(i)
        root.mkdir()
        try:
            trial(root, 'run', **hooks)
            trial(root, 'abandon' if undo else 'recover')
            locked = root / 'locked'
            if committed or (intent and not undo):
                assert stat.S_IMODE(locked.stat().st_mode) == 0
                rollback(discover(root), reporter=Reporter())
            assert not locked.exists()
        finally:
            if (root / 'locked').exists():
                (root / 'locked').chmod(0o700)
    (gold / 'locked').chmod(0o700)


def test_hidden_write_refuses_rollback_and_restores_the_seal(tmp_path):
    require(tmp_path, 'modes')
    directory = tmp_path / 'locked'
    directory.mkdir()
    child = directory / 'data'
    child.write_bytes(b'old')
    handles = []

    def apply(c):
        stage = c.home.writable('locked/data')
        stage.write_bytes(b'published')
        handles.append(stage.open('r+b'))
        c.home.chmod('locked', 0)

    inst = discover(tmp_path)
    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    try:
        run(inst, (m,), reporter=Reporter(), evidence=None)
        with handles[0] as handle:
            handle.write(b'foreign!!')
        with pytest.raises(ChangedPathError, match=r'changed.*since upgrade'):
            rollback(inst, reporter=Reporter())
        assert stat.S_IMODE(directory.stat().st_mode) == 0
    finally:
        directory.chmod(0o700)
    assert child.read_bytes() == b'foreign!!'


def test_workspace_seal_refused_in_step(tmp_path):
    require(tmp_path, 'modes')
    if os.geteuid() == 0:
        pytest.skip('root can traverse a mode-zero directory')

    def apply(c):
        with pytest.raises(UpgradeError, match='block a live upgrade workspace'):
            c.home.chmod('', 0)
        c.home.write_bytes('file', b'new')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert (tmp_path / 'file').read_bytes() == b'new'


@pytest.mark.parametrize('seal_first', [False, True])
def test_external_shard_and_seal_refuse_the_second_request(tmp_path, seal_first):
    require(tmp_path, 'modes')
    require(tmp_path, 'symlinks')
    if os.geteuid() == 0:
        pytest.skip('root can traverse a mode-zero directory')
    root = tmp_path / 'home'
    root.mkdir()
    external = tmp_path / 'external'
    external.mkdir()
    (root / 'alias').symlink_to(external, target_is_directory=True)
    (external / 'data').write_bytes(b'old')

    def apply(c):
        if seal_first:
            c.home.chmod('alias', 0)
            with pytest.raises(UpgradeError, match='block a live upgrade workspace'):
                c.home.write_bytes('alias/data', b'new')
            c.home.chmod('alias', 0o700)
        else:
            c.home.write_bytes('alias/data', b'new')
            with pytest.raises(UpgradeError, match='block a live upgrade workspace'):
                c.home.chmod('alias', 0)

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(root), (m,), reporter=Reporter(), evidence=None)
    assert (external / 'data').read_bytes() == (b'old' if seal_first else b'new')


@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize('undo', [False, True])
def test_interrupted_rollback_check_reseals_without_undo(tmp_path, when, undo):
    require(tmp_path, 'modes')
    if os.geteuid() == 0:
        pytest.skip('root does not need to reopen a seal')
    directory = tmp_path / 'locked'
    try:
        _attempt(tmp_path, 'run')
        proc = subprocess.run([sys.executable, __file__, tmp_path, f'check-{when}'],
                              capture_output=True, check=False)
        assert proc.returncode == 70, proc.stderr
        recover(discover(tmp_path), rollback=undo, reporter=Reporter())
        assert stat.S_IMODE(directory.stat().st_mode) == 0
        rollback(discover(tmp_path), reporter=Reporter())
        assert not directory.exists()
    finally:
        if directory.exists():
            directory.chmod(0o700)


def test_replay_does_not_bless_a_changed_sealed_subtree(tmp_path):
    require(tmp_path, 'modes')
    proc = subprocess.run([sys.executable, __file__, tmp_path, 'run'], capture_output=True, check=False,
                          env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': '2'})
    assert proc.returncode == 70, proc.stderr
    directory = tmp_path / 'locked'
    directory.chmod(0o700)
    (directory / 'child').write_bytes(b'foreign')
    directory.chmod(0)
    try:
        with pytest.raises(RecoveryRequiredError, match='changed'):
            recover(discover(tmp_path), rollback=False, reporter=Reporter())
        assert stat.S_IMODE(directory.stat().st_mode) == 0
        recover(discover(tmp_path), rollback=True, reporter=Reporter())
        assert not directory.exists()
    finally:
        if directory.exists():
            directory.chmod(0o700)


def test_nested_seals_keep_metadata_and_open_in_dependency_order(tmp_path):
    require(tmp_path, 'modes')
    original = tmp_path / 'source'
    original.write_bytes(b'copy')
    os.utime(original, ns=(1_600_000_000_123_456_789, 1_600_000_001_987_654_321))
    before = original.stat()
    outer = tmp_path / 'outer'
    inner = outer / 'inner'

    def apply(c):
        c.home.mkdir('outer', mode=0)
        c.home.mkdir('outer/inner', mode=0)
        c.home.copy('source', 'outer/inner/copy', preserve_metadata=True)

    inst = discover(tmp_path)
    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    try:
        run(inst, (m,), reporter=Reporter(), evidence=None)
        outer.chmod(0o700)
        inner.chmod(0o700)
        after = (inner / 'copy').stat()
        inner.chmod(0)
        outer.chmod(0)
        assert (after.st_atime_ns, after.st_mtime_ns) == (before.st_atime_ns, before.st_mtime_ns)
        rollback(inst, reporter=Reporter())
        assert not outer.exists()
    finally:
        if outer.exists():
            outer.chmod(0o700)
            if inner.exists():
                inner.chmod(0o700)


if __name__ == '__main__':
    _attempt(Path(sys.argv[1]), sys.argv[2])
