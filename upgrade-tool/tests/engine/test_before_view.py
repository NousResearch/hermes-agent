import sqlite3
from contextlib import closing

import pytest
from driver import Reporter, supports

from hermes_upgrade.engine.api import Migration, ReadOnlyViewError, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run


def test_before_view_tracks_pair_not_step(tmp_path):
    for name in ('rewrite', 'removed', 'moved'):
        (tmp_path / name).write_bytes(b'old')
    (tmp_path / 'rewrite').chmod(0o644)
    modes = supports(tmp_path, 'modes')
    links = supports(tmp_path, 'symlinks')
    if links:
        (tmp_path / 'alias').symlink_to('rewrite')
    with closing(sqlite3.connect(tmp_path / 'db', autocommit=True)) as db:
        db.executescript('CREATE TABLE t(x); INSERT INTO t VALUES (1)')
    readers = []

    def edit(c):
        h = c.home
        h.write_bytes('rewrite', b'new')
        h.remove('removed')
        h.move('moved', 'destination')
        h.chmod('rewrite', 0o600)
        h.store('db').execute('INSERT INTO t VALUES (2)').close()
        if links:
            h.remove('alias')
            h.create('alias', follow_symlinks=False).write_bytes(b'new alias')

    def check(c):
        h = c.home.before()
        assert h.before().id == h.id == c.home.id
        assert h.read_bytes('rewrite') == b'old'
        assert h.read_bytes('removed') == h.read_bytes('moved') == b'old'
        assert not h.exists('destination')
        if modes:
            assert h.info('rewrite').mode == 0o644
        if links:
            assert h.info('alias', follow_symlinks=False).link_target == 'rewrite'
        db = h.store_reader('db')
        readers.append(db)
        assert db.execute('SELECT x FROM t').fetchall() == [(1,)]
        with pytest.raises(sqlite3.OperationalError, match='readonly'):
            db.execute('INSERT INTO t VALUES (9)')
        for action in (lambda: h.writable('rewrite'), lambda: h.create('extra'),
                       lambda: h.write_bytes('rewrite', b'bad'), lambda: h.write_text('rewrite', 'bad'),
                       lambda: h.remove('removed'), lambda: h.move('moved', 'extra'),
                       lambda: h.move_store_raw('db', 'extra', companions={}),
                       lambda: h.copy('rewrite', 'extra'),
                       lambda: h.copy_text('rewrite', 'extra', encoding='utf-8', newline='\n'),
                       lambda: h.mkdir('extra'), lambda: h.chmod('rewrite', 0o700),
                       lambda: h.store('db'), lambda: h.discard('rewrite'),
                       lambda: h.copy_store('db', 'extra'), lambda: h.promote_store('db', 'extra')):
            with pytest.raises(ReadOnlyViewError):
                action()

    def check_next(c):
        h = c.home.before()
        assert h.read_bytes('rewrite') == b'new'
        assert not h.exists('removed') and not h.exists('moved')
        assert h.read_bytes('destination') == b'old'
        if modes:
            assert h.info('rewrite').mode == 0o600
        if links:
            assert h.read_bytes('alias') == b'new alias'
        assert h.store_reader('db').execute('SELECT x FROM t').fetchall() == [(1,), (2,)]
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            readers[0].execute('SELECT x FROM t')

    migrations = (
        Migration('a', 'b', (Step('edit', 'edit', 'root', lambda c: True, edit),
                             Step('check', 'check', 'root', lambda c: True, check))),
        Migration('b', 'c', (Step('next', 'next', 'root', lambda c: True, check_next),)),
    )
    run(discover(tmp_path), migrations, reporter=Reporter(), evidence=None)
