"""A ``state_meta`` receipt the authority reads back but cannot decode refuses ``storage_unavailable``, the one
signal callers map to a controlled response, instead of escaping as a bare ``JSONDecodeError`` (#167905).
``local_receipt`` already refused this way; these are the readers of the same rows that did not."""
import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._local import adopt_untracked_compression, local_physical_target, reset_local_target
from persistence.sqlite.authority._mutation_publish import reset_in_transaction
from persistence.sqlite.authority._runtime import ADMISSION_PREFIX, terminal_admission
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.authority._runtime_picks import picks_on
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.sessions import create_session

UNREADABLE = ['{"session_id":', '[]', '"s"', 'null']


@pytest.fixture
def db(tmp_path):
    holder = StoreHolder(tmp_path / 'state.db')
    yield holder
    holder.close()


def _store(db, key, value):
    db._conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (key, value))
    db._conn.commit()


@pytest.mark.parametrize('value', UNREADABLE)
@pytest.mark.parametrize('read', [
    lambda db: local_physical_target(db._conn, 's'),
    lambda db: picks_on(db._conn, 's'),
    lambda db: db._execute_write(lambda conn: reset_in_transaction(db, conn, 's', {})),
], ids=['local_physical_target', 'picks_on', 'reset_in_transaction'])
def test_unreadable_local_receipt_refuses_storage_unavailable(db, read, value):
    _store(db, POLICY_PREFIX + 's', value)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        read(db)


@pytest.mark.parametrize('value', UNREADABLE)
def test_unreadable_terminal_admission_refuses_storage_unavailable(db, value):
    _store(db, ADMISSION_PREFIX + 'a', value)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        terminal_admission(db._conn, 'a')


@pytest.mark.parametrize('value', UNREADABLE)
def test_reset_of_an_unreadable_local_receipt_refuses_storage_unavailable(db, value):
    epoch = begin_runtime_epoch(db, instance_id='owner')
    create_session(db, 'p', source='cli')
    db._execute_write(lambda conn: conn.execute("UPDATE sessions SET chat_id='s' WHERE id='p'"))
    _store(db, POLICY_PREFIX + 's', value)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        reset_local_target(db, epoch=epoch, parent_session_id='p', entry={})


@pytest.mark.parametrize('value', UNREADABLE)
def test_adopting_into_an_unreadable_local_receipt_leaves_it_unchanged(db, value):
    epoch = begin_runtime_epoch(db, instance_id='owner')
    _store(db, POLICY_PREFIX + 's', value)
    adopt_untracked_compression(db, epoch=epoch, session_id='s', expected=object())
    assert db._conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + 's',)).fetchone()[0] == value
