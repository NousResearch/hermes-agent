"""The reader can rule out work, not select the claim batch or certify another store's health."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import os
import sqlite3
import subprocess
import sys
from threading import Event

import pytest

from persistence import StoreReplaced
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.sqlite._state.health import storage_state
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture
def scope(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        store.sessions.create(NewSession('scan', 'desktop'))
        a, b = (store.messages.append('scan', NewMessage('user', text)) for text in ('one', 'two'))
        yield store, store.messages._store.holder(), a, b


def test_batch_is_never_empty_during_a_to_b_handoff(scope, monkeypatch):
    store, holder, a, b = scope
    store.messages.set_reaction('scan', a, 'A', author='user')
    atomic = holder._execute_write

    def handoff(fn, **kwargs):
        monkeypatch.setattr(holder, '_execute_write', atomic)
        # B is committed BEFORE A goes away: there is no instant with zero unseen reactions.
        store.messages.set_reaction('scan', b, 'B', author='user')
        store.messages.set_reaction('scan', a, None, author='user')
        return atomic(fn, **kwargs)

    monkeypatch.setattr(holder, '_execute_write', handoff)
    first = [(r.row_id, r.emoji) for r in store.messages.take_unseen_reactions('scan')]
    second = [(r.row_id, r.emoji) for r in store.messages.take_unseen_reactions('scan')]
    assert (first, second) == ([(b, 'B')], [])


@pytest.mark.skipif(os.name != 'posix', reason='replace an open SQLite file on POSIX')
@pytest.mark.parametrize('reader_fails', (False, True), ids=('empty-scan', 'malformed-scan-busy-writer'))
def test_replaced_file_is_not_empty_or_quarantined(scope, monkeypatch, reader_fails):
    store, holder, _, _ = scope
    path = holder.db_path
    replacement = path.with_suffix('.new')
    with closing(sqlite3.connect(replacement)) as new:
        new.execute('CREATE TABLE healthy (id INTEGER PRIMARY KEY)')
    read = holder._read_ctx
    entered, release = Event(), Event()

    def hold_mutex():
        with holder._lock:
            entered.set()
            release.wait(0.25)

    class ReportMalformed:
        def execute(self, sql, *args):
            assert sql.startswith('SELECT id, display_metadata')
            raise sqlite3.DatabaseError('database disk image is malformed')

    with ThreadPoolExecutor(1) as worker:
        @contextmanager
        def swap(**kwargs):
            with read(**kwargs) as conn:
                if not kwargs.get('pooled_only'):
                    yield conn
                    return
                subprocess.run([sys.executable, '-I', '-c', 'import os,sys; os.replace(sys.argv[1],sys.argv[2])',
                                str(replacement), str(path)], check=True, timeout=5)
                if not reader_fails:
                    yield conn
                    return
                owner = worker.submit(hold_mutex)
                assert entered.wait(3)
                try:
                    yield ReportMalformed()  # Only the SQLite error is injected.
                finally:
                    release.set()
                    owner.result(timeout=3)

        monkeypatch.setattr(holder, '_read_ctx', swap)
        with pytest.raises(StoreReplaced):
            store.messages.take_unseen_reactions('scan')
    with pytest.raises(StoreReplaced):
        store.sessions.touch_activity('scan', at=1)
    assert storage_state(path) == 'ok'
    with closing(sqlite3.connect(path.as_uri() + '?immutable=1', uri=True)) as verifier:
        assert verifier.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        assert verifier.execute("SELECT name FROM sqlite_master WHERE name='healthy'").fetchone()
