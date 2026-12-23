import hashlib
import io
import os

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run


def test_fingerprint_uses_visible_image_in_predicate_and_after_move(tmp_path):
    data = b'initial' * 200_000
    (tmp_path / 'old').write_bytes(data)

    def needed(c):
        assert c.home.fingerprint('old') == (len(data), hashlib.sha256(data).hexdigest())
        assert c.home.fingerprint('missing') is None
        assert c.home.fingerprint('') is None
        return True

    def apply(c):
        h = c.home
        h.write_bytes('old', b'new')
        h.move('old', 'new')
        assert h.fingerprint('old') is None
        assert h.fingerprint('new') == (3, hashlib.sha256(b'new').hexdigest())

    m = Migration('a', 'b', (Step('hash', 'hash', 'root', needed, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert (tmp_path / 'new').read_bytes() == b'new'


@pytest.mark.skipif(os.name == 'nt', reason='requires replacing a pathname through an open descriptor')
def test_fingerprint_uses_the_open_inode_and_never_reads_all_bytes(tmp_path, monkeypatch):
    p = tmp_path / 'file'
    p.write_bytes(b'old')
    replacement = tmp_path / 'replacement'
    replacement.write_bytes(b'replacement')
    open_file = os.open

    def swap(path, flags, *args, **kwargs):
        fd = open_file(path, flags, *args, **kwargs)
        if path == p:
            replacement.replace(p)
        return fd

    open_stream = os.fdopen

    class Bounded(io.BufferedReader):
        def read(self, size=-1):
            assert size >= 0, 'unbounded whole-file read'
            return super().read(size)

    def bounded(fd, mode, **kwargs):
        return Bounded(open_stream(fd, mode, buffering=0, **kwargs))

    def needed(c):
        with monkeypatch.context() as mp:
            mp.setattr(os, 'open', swap)
            mp.setattr(os, 'fdopen', bounded)
            assert c.home.fingerprint('file') == (3, hashlib.sha256(b'old').hexdigest())
        return False

    m = Migration('a', 'b', (Step('hash', 'hash', 'root', needed, lambda c: None),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)


def test_fingerprint_propagates_denied_access(tmp_path):
    require(tmp_path, 'modes')
    directory = tmp_path / 'private'
    directory.mkdir()
    (directory / 'file').write_bytes(b'data')
    directory.chmod(0)

    def needed(c):
        with pytest.raises(PermissionError):
            c.home.fingerprint('private/file')
        return False

    m = Migration('a', 'b', (Step('hash', 'hash', 'root', needed, lambda c: None),))
    try:
        run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    finally:
        directory.chmod(0o700)
