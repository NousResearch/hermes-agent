import os
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry

CASES = [
    ('responses-open', '1.0.2', 'response_store.db'),
    ('metrics-open', '1.0.2', 'telemetry/shared_metrics/metrics.sqlite3'),
    ('metrics-latch', '1.0.2', 'telemetry/shared_metrics/metrics.sqlite3'),
    ('projects-open', '1.0.2', 'projects.db'),
    ('discord-open', '1.0.2', 'gateway/discord_message_recovery.db'),
    ('idempotency-open', '1.0.2', 'runs_idempotency.db'),
    ('retain-open', '0.23.5', 'retaindb_queue.db'),
    ('holographic-open', '0.21.6', 'memory_store.db'),
]


def seed(path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE unrelated(n INTEGER)')
        if name == 'metrics-latch':
            db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY,value TEXT)')
            db.execute('INSERT INTO telemetry_state VALUES (?,?)',
                       ('daily_once:hermes.desktop.feature_use:{"area":"projects"}', '9999-12-31'))


def execute(root, name, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(source, target).steps if step.id == name]
    installation = discover(root)
    return run(installation, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=detect(installation)).owed


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('damage', ['garbage', 'integrity'])
def test_damaged_store_does_not_block_healthy_profile(tmp_path, name, target, key, damage):
    bad = tmp_path / key
    good = tmp_path / 'profiles/healthy' / key
    seed(good, name)
    original_good = good.read_bytes()
    if damage == 'garbage':
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b'not SQLite')
    else:
        seed(bad, name)
        with closing(sqlite3.connect(bad)) as db, db:
            db.execute('CREATE TABLE broken(a INTEGER, b INTEGER)')
            db.execute('INSERT INTO broken VALUES (1, 2)')
            db.execute('CREATE INDEX broken_index ON broken(a)')
            db.execute('PRAGMA writable_schema=ON')
            db.execute('UPDATE sqlite_master SET sql=? WHERE name=?',
                       ('CREATE INDEX broken_index ON broken(b)', 'broken_index'))
        with closing(sqlite3.connect(bad)) as db:
            assert db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]
    original = bad.read_bytes(), bad.stat().st_ino
    owed = execute(tmp_path, name, target)
    assert len(owed) == 1 and owed[0].kind == 'damaged' and key in owed[0].message
    # PASSES.md Q07: pre-existing damage is reported under its audit ID, path only.
    assert owed[0].message.startswith('Q07: ')
    assert (bad.read_bytes(), bad.stat().st_ino) == original
    assert good.read_bytes() != original_good


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('entry', ['file', 'directory'])
def test_unwritable_opener_keeps_original(tmp_path, name, target, key, entry):
    # On Windows a file mode without write bits is the read-only attribute (RM4: refused there too);
    # directory mode bits do not gate file creation on Windows.
    if os.name == 'nt' and entry == 'directory':
        pytest.skip('directory mode bits do not gate file creation on Windows')
    root = tmp_path / 'home'
    bad = root / 'profiles/blocked' / key
    good = root / 'profiles/healthy' / key
    seed(bad, name)
    seed(good, name)
    # Keep the transaction workspace writable; only the datum or its parent is denied.
    readonly = bad if entry == 'file' else bad.parent
    readonly.chmod(0o444 if entry == 'file' else 0o555)
    original = bad.read_bytes(), bad.stat().st_ino
    try:
        owed = execute(root, name, target)
        assert len(owed) == 1 and owed[0].kind == 'damaged' and key in owed[0].message
        # A failed opener is not Q07 damage: the original is intact.
        assert not owed[0].message.startswith('Q07')
        assert (bad.read_bytes(), bad.stat().st_ino) == original
    finally:
        readonly.chmod(0o644 if entry == 'file' else 0o755)
