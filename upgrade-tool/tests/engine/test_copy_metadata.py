import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, supports

from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import Migration, Step, StepContext
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, rollback, run


def test_metadata_copy_uses_pending_mode(tmp_path):
    if not supports(tmp_path, 'modes'):
        pytest.skip('requires mode bits')
    source = tmp_path / 'original'
    source.write_bytes(b'copy me')
    source.chmod(0o644)

    def apply(c):
        c.home.chmod('original', 0o640)
        c.home.copy('original', 'backup', preserve_metadata=True)

    migration = Migration('a', 'b', (Step('copy', 'copy', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (migration,), reporter=Reporter(), evidence=None)
    assert stat.S_IMODE((tmp_path / 'backup').stat().st_mode) == 0o640


def test_writable_handle_supersedes_preserved_copy_times(tmp_path):
    source = tmp_path / 'original'
    source.write_bytes(b'copy me')
    original = 1_500_000_000_123_456_789
    edited = 1_600_000_000_987_654_321
    os.utime(source, ns=(original, original))

    def apply(c):
        c.home.copy('original', 'backup', preserve_metadata=True)
        stage = c.home.writable('backup')
        stage.write_bytes(b'edited')
        os.utime(stage, ns=(edited, edited))

    migration = Migration('a', 'b', (Step('copy', 'copy', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (migration,), reporter=Reporter(), evidence=None)
    backup = tmp_path / 'backup'
    assert backup.stat().st_mtime_ns == edited
    assert backup.read_bytes() == b'edited'


@pytest.mark.parametrize('cross_home', [False, True])
def test_metadata_copy_uses_overlay_source_timestamp(tmp_path, cross_home):
    profile = tmp_path / 'profiles' / 'p'
    profile.mkdir(parents=True)
    source = tmp_path / 'auth.json'
    source.write_bytes(b'not valid JSON')
    os.utime(source, ns=(1_600_000_000_123_456_789, 1_600_000_001_987_654_321))
    if supports(tmp_path, 'modes'):
        source.chmod(0o600)
    original_mtime = source.stat().st_mtime_ns
    original_atime = source.stat().st_atime_ns

    def apply(c: StepContext) -> None:
        c.root.move('auth.json', 'moved.json')
        destination = c.homes[1] if cross_home else c.root
        destination.copy('moved.json', 'backup.json', preserve_metadata=True, source_home=c.root)
        staged = destination.info('backup.json')
        assert staged is not None and staged.mtime_ns == original_mtime

    inst = discover(tmp_path)
    m = Migration('a', 'b', (Step('copy', 'copy', 'root', lambda c: True, apply),))
    run(inst, (m,), reporter=Reporter(), evidence=None)
    destination = (profile if cross_home else tmp_path) / 'backup.json'
    info = destination.stat()
    assert (info.st_atime_ns, info.st_mtime_ns) == (original_atime, original_mtime)
    if supports(tmp_path, 'modes'):
        assert stat.S_IMODE(info.st_mode) == 0o600
    assert destination.read_bytes() == b'not valid JSON'
    rollback(inst, reporter=Reporter())
    assert not destination.exists() and source.stat().st_mtime_ns == original_mtime


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('after', [False, True])
def test_copy_timestamps_survive_interruption(tmp_path, after, undo):
    p = tmp_path / 'original'
    p.write_bytes(b'copy me')
    os.utime(p, ns=(1_500_000_000_123_456_789, 1_600_000_000_987_654_321))
    original = p.stat()
    args = [sys.executable, __file__, tmp_path, str(after)]
    result = subprocess.run(args, capture_output=True, check=False)
    assert result.returncode == 70, result.stderr
    recover(discover(tmp_path), rollback=undo, reporter=Reporter())
    dst = tmp_path / 'backup'
    if undo:
        assert not dst.exists()
    else:
        info = dst.stat()
        assert (info.st_atime_ns, info.st_mtime_ns) == (original.st_atime_ns, original.st_mtime_ns)
        assert dst.read_bytes() == b'copy me'
    assert p.read_bytes() == b'copy me'


def _crash_worker(root, after):
    real_utime = os.utime

    def cut(path, *args, **kwargs):
        if path == root / 'backup':
            if after:
                real_utime(path, *args, **kwargs)
            else:
                # Model a fingerprint read perturbing atime on a relatime mount.
                real_utime(path, ns=(1_700_000_000_000_000_000, path.stat().st_mtime_ns))
            os._exit(70)
        real_utime(path, *args, **kwargs)

    txn.os.utime = cut

    def apply(c):
        c.home.copy('original', 'backup', preserve_metadata=True)

    migration = Migration('a', 'b', (Step('copy', 'copy', 'root', lambda c: True, apply),))
    run(discover(root), (migration,), reporter=Reporter(), evidence=None)


if __name__ == '__main__':
    _crash_worker(Path(sys.argv[1]), sys.argv[2] == 'True')
