"""A worker sends the compaction prompt inside ``compression.archive`` only to an owner that advertised it."""
import json
import threading

import pytest

from agent.managed_worker_detach.channel import DetachedRPC
from agent.runtime_session_child import ChildSessionStore
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_session

CURRENT, LEGACY = {'compaction_prompt': True}, {'dispatch_receipts': True}
ATOMIC = [('compression.archive', True)]
SEPARATE = [('compression.archive', False), ('session.prompt', True)]


class Owner:
    """The real receipt transaction. ``legacy`` puts back the closed field set an owner predating the
    prompt field checks in its handler, i.e. after the exact-replay lookup."""

    def __init__(self, db, monkeypatch, *, legacy):
        from persistence.sqlite.workers import _compression
        self.db, self.legacy, self.sent = db, legacy, []
        current = _compression.WORKER_COMPRESSION_HANDLERS['compression.archive']

        def archive(holder, conn, sid, payload):
            if self.legacy and 'system_prompt' in payload:
                raise AuthorityRefusal('invalid_params')
            return current(holder, conn, sid, payload)
        monkeypatch.setitem(_compression.WORKER_COMPRESSION_HANDLERS, 'compression.archive', archive)

    def __call__(self, method, *, _attachment=None, **params):
        self.sent.append((params['operation'], 'system_prompt' in params['payload']))
        return self.db.worker_executions.persist_operation(**params)


@pytest.fixture
def start(tmp_path, monkeypatch):
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, 's', 'cli', system_prompt='OLD')
    scope = dict(epoch=db.runtime.begin_epoch(instance_id='first'), execution_id='worker', session_id='s', generation=0)
    db.worker_executions.register(**scope, kind='compute', adoption_secret='private')
    stores = []

    def make(adopted, *, legacy, wrap=lambda rpc: rpc):
        owner = Owner(db, monkeypatch, legacy=legacy)
        store = RuntimeSessionStore(wrap(owner), scope, tmp_path / 'outbox', adopted)
        stores.append(store)
        store.append_messages_batch('s', [{'role': 'user', 'content': 'question'}])
        owner.sent.clear()
        return db, owner, store
    yield make
    for store in stores:
        store._outbox_owner.close()
    db.close()


def _compact(store, text='summary', prompt='NEW'):
    return store.archive_and_compact('s', [{'role': 'user', 'content': text}], system_prompt=prompt)


def _stored(db):
    return [row['content'] for row in transcript_rows(db, 's')], session_row(db, 's')['system_prompt']


@pytest.mark.parametrize('adopted, legacy, writes', [
    (CURRENT, False, ATOMIC), (LEGACY, True, SEPARATE), (None, True, SEPARATE),
    ({'compaction_prompt': 1}, True, SEPARATE),
])
def test_compaction_lands_on_either_owner_and_later_writes_continue(start, adopted, legacy, writes):
    db, owner, store = start(adopted, legacy=legacy)
    assert _compact(store) == 1
    assert owner.sent == writes
    store.append_messages_batch('s', [{'role': 'user', 'content': 'next'}])
    assert _stored(db) == (['summary', 'next'], 'NEW')
    assert store.journal['pending'] == [] and store.failure is None


def test_each_adoption_renegotiates_the_prompt_field(start):
    db, owner, store = start(LEGACY, legacy=True)
    epoch = store.scope['epoch']
    store.adopt({'owner_epoch': epoch, **CURRENT})
    owner.legacy = False
    _compact(store, 'one')
    store.adopt({'owner_epoch': epoch, **LEGACY})
    owner.legacy = True
    _compact(store, 'two', 'NEWER')
    assert owner.sent == ATOMIC + SEPARATE
    assert _stored(db) == (['two'], 'NEWER')


def test_a_reattached_successor_never_asked_gets_the_separate_write(start):
    """A detached worker follows a restarted owner without a second ``worker.adopt``; its children too."""
    class Channel:
        lock, attachments, epoch, orphaned, reattached_at = threading.RLock(), 0, None, False, None
    channel = Channel()
    db, owner, store = start(CURRENT, legacy=False, wrap=lambda rpc: DetachedRPC(rpc, channel))
    child = ChildSessionStore.__new__(ChildSessionStore)
    assert child.owner_takes_compaction_prompt() is False
    child.parent = store
    assert child.owner_takes_compaction_prompt() is True
    _compact(store, 'one')
    channel.epoch, channel.attachments = db.runtime.begin_epoch(instance_id='second'), 1
    db.worker_executions.adopt(**dict(store.scope, epoch=channel.epoch), adoption_secret='private')
    owner.legacy = True
    assert child.owner_takes_compaction_prompt() is False
    _compact(store, 'two', 'NEWER')
    assert owner.sent == ATOMIC + SEPARATE
    assert _stored(db) == (['two'], 'NEWER')


def test_a_refused_second_write_does_not_undo_the_compaction(start):
    db, owner, store = start(LEGACY, legacy=True)
    conn = raw_holder(db)._conn
    conn.execute("CREATE TEMP TRIGGER reject BEFORE UPDATE OF system_prompt_hash ON sessions "
                 "BEGIN SELECT RAISE(ABORT, 'prompt refused'); END")
    assert _compact(store) == 1
    assert _stored(db) == (['summary'], 'OLD')
    # The unstored prompt stays the journal's next entry: nothing overtakes it, and a retry lands it.
    with pytest.raises(WorkerPersistenceError, match='prompt refused'):
        store.append_messages_batch('s', [{'role': 'user', 'content': 'next'}])
    conn.execute('DROP TRIGGER reject')
    store.retry_pending()
    assert _stored(db) == (['summary'], 'NEW')
    assert owner.sent == [*SEPARATE, ('session.prompt', True)]


def test_failed_row_stamps_do_not_undo_the_compaction(start):
    db, owner, store = start(CURRENT, legacy=False)
    store.rpc = lambda method, **params: {**owner(method, **params), 'annotations': []}
    assert _compact(store) == 1
    assert _stored(db) == (['summary'], 'NEW')


def test_a_refused_archive_is_not_resent_or_followed_by_a_prompt(start):
    db, owner, store = start(CURRENT, legacy=True)  # an owner that breaks its own advertisement
    with pytest.raises(WorkerPersistenceError, match='invalid_params'):
        _compact(store)
    assert owner.sent == ATOMIC
    assert _stored(db) == (['question'], 'OLD')
    assert store.journal['pending'] == [] and store.failure is None  # released: the worker keeps saving


def test_a_lost_reply_replays_the_same_entry_on_an_older_successor(start):
    db, owner, store = start(CURRENT, legacy=False)

    def lost(method, **params):
        owner(method, **params)
        raise TimeoutError('lost reply')
    store.rpc = lost
    with pytest.raises(TimeoutError):
        _compact(store)
    pending = json.loads(json.dumps(store.journal['pending']))
    store.adopt({'owner_epoch': store.scope['epoch'], **LEGACY})
    store.rpc, owner.legacy = owner, True
    assert store.journal['pending'] == pending  # rewriting it would change the receipt's digest
    store.retry_pending()
    assert owner.sent == ATOMIC * 2
    assert _stored(db) == (['summary'], 'NEW') and store.journal['pending'] == []
