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


def test_store_family_questions_follow_the_main_link(tmp_path):
    # The companions are those of the database the link names, also outside the home.
    root, storage = tmp_path / 'home', tmp_path / 'storage'
    root.mkdir()
    storage.mkdir()
    with closing(sqlite3.connect(storage / 'real.db', autocommit=True)) as c:
        c.execute('pragma journal_mode=wal')
        c.execute('create table t(x)')
    (storage / 'real.db-shm').mkdir()
    (root / 'store-journal').write_bytes(b'beside the link')
    try:
        (root / 'store').symlink_to(storage / 'real.db')
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    view, = readonly_views(discover(root))
    side = view.companion('store', '-shm')
    assert side is not None and side.kind == 'dir'
    assert view.companion('store', '-journal') is None
    assert view.store_wal_mode('store') is True
    directory = view.store_directory('store')
    assert directory is not None and directory.kind == 'dir'
    assert view.companion('absent', '-wal') is None and view.store_wal_mode('absent') is False


def test_store_family_questions_when_the_link_cannot_be_addressed(tmp_path, monkeypatch):
    # Windows: a dangling link whose literal text has slashes (_link_target); info() says None too.
    def missing(rel, **kw):
        raise FileNotFoundError(rel)

    view, = readonly_views(discover(tmp_path))
    monkeypatch.setattr(view, '_resolve', missing)
    assert view.info('store') is None
    assert view.companion('store', '-wal') is None and view.store_directory('store') is None
    assert view.store_wal_mode('store') is False
