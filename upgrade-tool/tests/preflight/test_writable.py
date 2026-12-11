import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from hermes_upgrade.engine.api import Migration
from hermes_upgrade.engine.home import discover
from hermes_upgrade.preflight import ledger, liveness, required_capabilities, writability


def test_writability(tmp_path, monkeypatch):
    data = tmp_path / 'profiles/p/sub'
    data.mkdir(parents=True)
    (data / 'original').write_bytes(b'payload')
    inst = discover(tmp_path)

    def tree():
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in (tmp_path, *tmp_path.rglob('*'))}

    assert required_capabilities([Migration('a', 'b')]) == {'json', 'fts5', 'trigram', 'writable-schema'}
    before = tree()
    assert not writability(inst) and tree() == before
    real = Path.replace

    def deny(self, target):
        if self.parent == data:
            raise PermissionError('replace denied')
        return real(self, target)

    monkeypatch.setattr(Path, 'replace', deny)
    problem, = writability(inst)
    assert problem.code == 'not-writable' and problem.paths == (str(data),)
    assert tree() == before


def test_private_probe(tmp_path):
    root = tmp_path / 'home'
    root.mkdir()
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    path = root / 'state.db'
    with closing(sqlite3.connect(tmp_path / 'seed', autocommit=True)) as db:
        db.executescript('pragma journal_mode=wal; create table t(x); insert into t values(7)')
        for suffix in ('', '-wal'):
            shutil.copyfile(tmp_path / ('seed' + suffix), root / ('state.db' + suffix))
    inst = discover(root)
    before = root.stat().st_mtime_ns
    with ledger.reader(path, inst, probe_dir=scratch) as db:
        directory, = scratch.iterdir()
        if os.name != 'nt':
            assert directory.stat().st_mode & 0o777 == 0o700
        assert db.execute('select x from t').fetchone() == (7,)
    assert not list(scratch.iterdir())
    with pytest.raises(ValueError, match='outside'), ledger.reader(path, inst, probe_dir=root):
        pytest.fail('must not probe inside the installation')
    assert [p.code for p in liveness.check(inst, probe_dir=root)] == ['liveness-inconclusive']
    assert not liveness.check(inst, probe_dir=scratch)
    assert not list(scratch.iterdir()) and root.stat().st_mtime_ns == before
