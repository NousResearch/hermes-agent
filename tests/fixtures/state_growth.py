"""Helpers for retry-cache and space-reclaim behavioral tests through the current storage interface."""
from dataclasses import asdict

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, open_store_admin, profile_scope
from session_retention import run_auto_prune_and_vacuum
from tests.fixtures.storage_holder import raw_holder

MEDIA_ROOT = '/nonexistent/native-inputs'


def new_store(path):
    return open_persistence(profile_scope(home=path.parent), eager=True)


def admin(store):
    return open_store_admin(store.scope, read_only=False)


def create(store, sid, source='cli'):
    return store.sessions.create(NewSession(sid, source))


def append(store, sid, role, content):
    return store.messages.append(sid, NewMessage(role, content))


def prune(store, **kw):
    return store.maintenance.prune_sessions(media_root=MEDIA_ROOT, **kw).count


def auto_prune(store, **kw):
    return run_auto_prune_and_vacuum(store, admin(store), store_home=store.scope.profile_dir,
                                    media_root=MEDIA_ROOT, **kw)


def admit(store, **kw):
    row, created = store.admissions.admit(**kw)
    return asdict(row), created


def claim(store, **kw):
    row = store.admissions.claim(**kw)
    return None if row is None else asdict(row)


def flush(store, sid, messages):
    from agent.session_persistence import _db_flush_row
    from agent.transcript_repair import sync_flushed_message_markers
    from types import SimpleNamespace
    agent = SimpleNamespace(_persist_user_message_idx=None, _persist_user_message_override=None)
    rows = [_db_flush_row(agent, m, False) for m in messages]
    result = store.messages.append_batch(sid, [NewMessage.from_live(m) for m in rows])
    for row, outcome in zip(rows, result.outcomes):
        row.update({key: value for key, value in outcome.as_row_annotation().items() if value is not None})
    sync_flushed_message_markers(messages, rows)


def age(store, session_id, at):
    def write(conn):
        conn.execute('UPDATE sessions SET started_at=?, last_activity_at=? WHERE id=?', (at, at, session_id))
        conn.execute('UPDATE messages SET timestamp=? WHERE session_id=?', (at, session_id))
    raw_holder(store)._execute_write(write)
