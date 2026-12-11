"""Subprocess entry point: both migrations are convergent on their own and later outputs."""

import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path, UnsupportedOperation
from tempfile import TemporaryDirectory

import pytest

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.lock import LockHeldError, installation_lock
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, rollback, run


@contextmanager
def rolled_back(cause, *, match=None):
    """Assert both the durable outcome and the specific failure inside the migration."""
    with pytest.raises(MigrationRolledBackError, match=match) as failure:
        yield
    assert isinstance(failure.value.cause, cause)


def supports(root: Path, capability: str) -> bool:
    """Probe the test filesystem, not the OS label. Disable individually for local replay."""
    if capability in os.environ.get('HERMES_UPGRADE_TEST_DISABLE', '').split(','):
        return False
    with TemporaryDirectory(dir=root) as folder:
        source = Path(folder) / 'source'
        source.touch()
        link = Path(folder) / 'link'
        try:
            if capability == 'modes':
                source.chmod(0o640)
                return stat.S_IMODE(source.stat().st_mode) == 0o640
            if capability == 'symlinks':
                link.symlink_to(source.name)
                return link.is_symlink() and link.samefile(source)
            if capability == 'hardlinks':
                link.hardlink_to(source)
                return link.samefile(source)
        except (PermissionError, UnsupportedOperation, NotImplementedError):
            return False
        except OSError as exc:
            if getattr(exc, 'winerror', None) == 1314:  # ERROR_PRIVILEGE_NOT_HELD
                return False
            raise
    raise ValueError(capability)


def require(root: Path, capability: str) -> None:
    if not supports(root, capability):
        pytest.skip(f'{capability} unavailable on the test filesystem or disabled by test override')


class Reporter:
    def __init__(self):
        self.events = []

    def __getattr__(self, event):
        return lambda *a, **kw: self.events.append((event, a, kw))


def first(c):
    h = c.home
    h.write_text('note', 'one\n')
    h.create('new/sub/file').write_bytes(b'created')
    h.remove('gone')
    h.remove('tree')
    h.move('before', 'after')
    if h.exists('alias'):
        h.write_text('alias', 'linked')
    db = h.store('db')
    assert db.execute('select * from t').fetchall() == [(42,)]
    db.execute('insert into t values(43)')
    c.progress(1, 1)
    c.owe('toy', 'later')


def verify_first(c):
    assert c.home.store_reader('db').execute('select count(*) from t').fetchone() == (2,)
    assert list(c.home.glob('new/**/*.notfound')) == []
    assert list(c.home.glob('new/**/*')) == ['new/sub', 'new/sub/file']
    assert not c.home.exists('tree/leaf')


ONE = Migration('a', 'b', (Step('one', 'one', 'root', lambda c: c.home.exists('before'), first,
                                 verify_first),))
TWO = Migration('b', 'c', (Step('two', 'two', 'each-home', lambda c: c.home.read_text('note') != 'two\n',
                                 lambda c: c.home.write_text('note', 'two\n')),))


def main():
    cmd, path = sys.argv[1:]
    installation = discover(Path(path))
    reporter = Reporter()
    if cmd == 'lock':
        try:
            with installation_lock(installation.root):
                return 1
        except LockHeldError:
            return 0
    if cmd in ('recover', 'abandon'):
        recover(installation, rollback=cmd == 'abandon', reporter=reporter)
    elif cmd == 'rollback':
        rollback(installation, reporter=reporter)
    else:
        chain = {'run': (ONE, TWO), 'one': (ONE,), 'two': (TWO,)}[cmd]
        run(installation, chain, reporter=reporter, evidence=None)
    return 0


if __name__ == '__main__':
    sys.exit(main())
