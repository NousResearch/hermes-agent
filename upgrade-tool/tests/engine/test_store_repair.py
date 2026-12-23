import os
import sqlite3
import stat

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import SIDECARS, discover
from hermes_upgrade.engine.runner import rollback, run


def test_promote_repaired_store_and_keep_forensic_family(tmp_path):
    family = {'': b'damaged main', **{s: s.encode() for s in SIDECARS}}
    for suffix, data in family.items():
        (tmp_path / f'db{suffix}').write_bytes(data)

    def apply(c):
        h = c.home
        h.copy_store('db', 'forensic')
        h.copy_store('db', 'failed-candidate')
        broken = h.store('failed-candidate', raw=True)
        with pytest.raises(sqlite3.DatabaseError):
            broken.execute('select * from sqlite_schema').fetchall()
        h.discard('failed-candidate')
        assert not any(h.exists('failed-candidate' + s) for s in ('', *SIDECARS))
        candidate = h.store('candidate', raw=True)
        candidate.execute('pragma journal_mode=WAL')
        candidate.execute('create table repaired(id)')
        candidate.execute('insert into repaired values (7)')
        original = h.store('db', raw=True)
        with pytest.raises(sqlite3.DatabaseError):
            original.execute('select * from sqlite_schema').fetchall()
        h.promote_store('candidate', 'db')
        for closed in (original, candidate):
            with pytest.raises(sqlite3.ProgrammingError):
                closed.execute('select 1')
        assert h.store('db').execute('select * from repaired').fetchall() == [(7,)]
        assert not h.exists('candidate')
        for suffix, data in family.items():
            assert (tmp_path / f'db{suffix}').read_bytes() == data
            assert h.read_bytes(f'forensic{suffix}') == data

    inst = discover(tmp_path)
    migration = Migration('a', 'b', (Step('repair', 'repair', 'root', lambda c: True, apply),))
    run(inst, (migration,), reporter=Reporter(), evidence=None)
    for suffix, data in family.items():
        assert (tmp_path / f'forensic{suffix}').read_bytes() == data
        if suffix:
            assert not (tmp_path / f'db{suffix}').exists()
    rollback(inst, reporter=Reporter())
    for suffix, data in family.items():
        assert (tmp_path / f'db{suffix}').read_bytes() == data
        assert not (tmp_path / f'forensic{suffix}').exists()


def test_promotion_scratch_never_wider_than_destination(tmp_path, monkeypatch):
    require(tmp_path, 'modes')
    target = tmp_path / 'db'
    with sqlite3.connect(target, autocommit=True) as db:
        db.execute('create table old(x)')
    db.close()
    target.chmod(0o600)
    observed = []
    real_open = os.open

    def observed_open(path, flags, mode=0o777, **kwargs):
        fd = real_open(path, flags, mode, **kwargs)
        if getattr(path, 'name', '').startswith('.promote-') and flags & os.O_CREAT:
            observed.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return fd

    monkeypatch.setattr(os, 'open', observed_open)

    def apply(c):
        h = c.home
        h.store('candidate').execute('create table repaired(x)')
        h.chmod('candidate', 0o644)
        h.promote_store('candidate', 'db')

    migration = Migration('a', 'b', (Step('repair', 'repair', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (migration,), reporter=Reporter(), evidence=None)
    assert observed == [0o600] and stat.S_IMODE(target.stat().st_mode) == 0o600
