import sqlite3
from contextlib import closing

import pytest

from hermes_upgrade.engine.api import ReadOnlyViewError
from hermes_upgrade.engine.home import discover, readonly_views


def test_original(tmp_path):
    p = tmp_path / 'store'
    with closing(sqlite3.connect(p, autocommit=True)) as c:
        c.execute('create table t(x)')
    view, = readonly_views(discover(tmp_path))
    mtime, data = p.stat().st_mtime_ns, p.read_bytes()
    with closing(view.store_reader('store')) as r:
        assert r.execute('select * from t').fetchall() == []
    assert (mtime, data) == (p.stat().st_mtime_ns, p.read_bytes())
    assert not list(tmp_path.glob('store-*'))
    with closing(sqlite3.connect(p, autocommit=True)) as c:
        c.execute('pragma journal_mode=wal')
        c.execute('insert into t values(3)')
        snapshot = {q: q.read_bytes() for q in tmp_path.glob('store*')}
        with closing(view.store_reader('store')) as r:
            assert r.execute('select * from t').fetchall() == [(3,)]
            with pytest.raises(sqlite3.OperationalError):
                r.execute('delete from t')
        assert snapshot == {q: q.read_bytes() for q in tmp_path.glob('store*')}
    for name, args in [('create', ('x',)), ('writable', ('x',)), ('write_text', ('x', 'a')),
                       ('write_bytes', ('x', b'a')), ('move', ('a', 'b')), ('remove', ('x',)),
                       ('store', ('x',))]:
        with pytest.raises(ReadOnlyViewError):
            getattr(view, name)(*args)
    for rel in ('../bad', '/bad', '.upgrade/lock'):
        with pytest.raises(ValueError):
            view.exists(rel)
