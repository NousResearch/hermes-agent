"""Subprocess entry point: both migrations are convergent on their own and later outputs."""

import sys
from pathlib import Path

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.lock import LockHeldError, installation_lock
from hermes_upgrade.engine.runner import recover, rollback, run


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
