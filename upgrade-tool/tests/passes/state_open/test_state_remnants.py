"""EM-05-REMNANTS through the shipped state-open pass: companions of a state.db that is gone."""

import itertools
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_state_open import MIGRATION

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import rollback, run
from hermes_upgrade.passes import registry

BITS = (0o600,) if os.name == 'nt' else (0, 0o600)
CASES = [case for n in (1, 2, 3) for case in itertools.combinations(('-journal', '-wal', '-shm'), n)]


@pytest.mark.skipif(os.name != 'nt' and os.geteuid() == 0, reason='root ignores stored modes')
@pytest.mark.parametrize('target', ['0.21.3', MIGRATION.target])
@pytest.mark.parametrize('bits', BITS, ids=oct)
@pytest.mark.parametrize('suffixes', CASES, ids='+'.join)
def test_new_state_db_beside_stale_companions(tmp_path, suffixes, bits, target):
    (tmp_path / 'config.yaml').write_text('database: {journal_mode: DELETE}\n')
    sides = [Path(f'{tmp_path / "state.db"}{suffix}') for suffix in suffixes]
    for side in sides:
        side.write_bytes(b'old remnant')
        side.chmod(bits)
    before = {side: side.stat().st_ino for side in sides}
    migration = MIGRATION if target == MIGRATION.target else registry.migration('0.21.2', target)
    steps = tuple(step for step in migration.steps if step.id == 'state-open')
    installation = discover(tmp_path)
    result = run(installation, [type(migration)(migration.source, target, steps)],
                 reporter=Mock(spec=Reporter), evidence=detect(installation))
    assert result.completed == 1 and not result.owed
    with closing(sqlite3.connect(f'{(tmp_path / "state.db").as_uri()}?mode=ro', uri=True)) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='sessions'").fetchone()
    # SQLite unlinks the journal and the WAL; the opener's chmod reaches the -shm, no write does.
    assert [side for side in sides if side.exists()] == [side for side in sides if side.name.endswith('-shm')]
    for side in sides:
        if side.exists():
            side.chmod(0o600)
            assert side.read_bytes() == b'old remnant'
            side.chmod(bits)
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter), force=True)
    assert not (tmp_path / 'state.db').exists()
    if os.name != 'nt':
        assert {side: (side.stat().st_ino, stat.S_IMODE(side.stat().st_mode)) for side in sides
                if not side.name.endswith('-shm')} == {
                    side: (ino, bits) for side, ino in before.items() if not side.name.endswith('-shm')}
