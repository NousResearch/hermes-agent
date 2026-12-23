import stat
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run


@pytest.mark.parametrize('previous', ['absent', 'original', 'staged'])
def test_failed_write_leaves_previous_overlay_image(tmp_path, monkeypatch, previous):
    p = tmp_path / 'cache'
    if previous != 'absent':
        p.write_bytes(b'old')
    original_write = Path.write_bytes

    def partial(path, data):
        if data == b'broken':
            original_write(path, b'partial')
            raise OSError('disk full')
        return original_write(path, data)

    monkeypatch.setattr(Path, 'write_bytes', partial)

    def apply(c):
        if previous == 'staged':
            c.home.write_bytes('cache', b'good')
        with pytest.raises(OSError, match='disk full'):
            c.home.write_text('cache', 'broken')
        assert c.home.exists('cache') == (previous != 'absent')
        if previous != 'absent':
            assert c.home.read_bytes('cache') == (b'old' if previous == 'original' else b'good')
        c.home.write_bytes('other', b'kept')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert (tmp_path / 'other').read_bytes() == b'kept'
    if previous != 'absent':
        assert p.read_bytes() == (b'old' if previous == 'original' else b'good')
    else:
        assert not p.exists()


def test_first_write_preserves_pending_chmod(tmp_path):
    require(tmp_path, 'modes')
    p = tmp_path / 'cache'
    p.write_bytes(b'old')
    p.chmod(0o644)

    def apply(c):
        c.home.chmod('cache', 0o600)
        c.home.write_bytes('cache', b'new')
        assert c.home.info('cache').mode == 0o600

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert p.read_bytes() == b'new' and stat.S_IMODE(p.stat().st_mode) == 0o600
