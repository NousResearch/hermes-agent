"""The startup quarantine fence uses the database owner's wait budget (#110607)."""
import sqlite3

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.dbfile import quarantine_cross_process_lock


@pytest.mark.parametrize('setting', ['', 'banana', '-1', '0', '.nan', '.inf', 'true'])
def test_unusable_wait_keeps_the_default(tmp_path, setting):
    from persistence.sqlite._holder import _configured_quarantine_lock_timeout
    from persistence.sqlite._state.dbfile import DEFAULT_QUARANTINE_LOCK_TIMEOUT

    (tmp_path / 'config.yaml').write_text(f'sessions:\n  quarantine_lock_timeout: {setting}\n')
    assert _configured_quarantine_lock_timeout(tmp_path) == DEFAULT_QUARANTINE_LOCK_TIMEOUT


def test_held_fence_uses_store_home_budget_and_preserves_database(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text('sessions:\n  quarantine_lock_timeout: 1.5\n')
    home = tmp_path / 'profiles' / 'worker'
    home.mkdir(parents=True)
    (home / 'config.yaml').write_text('sessions:\n  quarantine_lock_timeout: 0.04\n')
    db = home / 'state.db'
    original = bytes(4096)
    db.write_bytes(original)
    with quarantine_cross_process_lock(db) as acquired:
        assert acquired
        with pytest.raises(sqlite3.DatabaseError):
            StoreHolder(db)
    assert db.read_bytes() == original
    waits = [record.getMessage() for record in caplog.records if 'not acquired within' in record.getMessage()]
    assert len(waits) == 2
    assert all('0.04s' in message for message in waits), waits
