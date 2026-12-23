"""SQLite fixtures for the migrated Web Push tests.

Only fault injection and SQL assertions use the holder. Admissions and enrollment
under test go through the real profile-scoped repositories.
"""
from pathlib import Path

from gateway.session_authority import admission_row
from persistence.authority.admissions import CapturedResult
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.errors import AuthorityRefusal as RuntimeStoreError
from persistence.sqlite import SQLiteBackend
from persistence_assembly import profile_scope


class PushFixtureStore:
    def __init__(self, path):
        self.db_path = Path(path)
        scope = profile_scope(home=self.db_path.parent)
        self._backend = SQLiteBackend({scope.hermes_home_key: self.db_path})
        self.persistence = self._backend.open(scope)
        self.persistence.ready()
        self._holder = self.persistence.holder()

    def __getattr__(self, name):
        return getattr(self.persistence, name)

    @property
    def _execute_write(self):
        return self._holder._execute_write

    @_execute_write.setter
    def _execute_write(self, callback):
        self._holder._execute_write = callback

    def _read_ctx(self):
        return self.persistence.holder()._read_ctx()

    def create_session(self, session_id, source, **kwargs):
        return self.sessions.create(NewSession(session_id, source, **kwargs))

    def get_session(self, session_id):
        with self._read_ctx() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            return dict(row) if row is not None else None

    def set_session_title(self, session_id, title):
        return self.sessions.set_title(session_id, title)

    def get_session_title(self, session_id):
        return self.sessions.get_title(session_id)

    def delete_session(self, session_id):
        return self.sessions.delete(session_id, media_root=str(self.db_path.parent / "media"))

    def publish_compression_child(self, *, parent_session_id, child_session_id, source, messages, **kwargs):
        return self.lineage.publish_compression_child(
            parent_session_id, CompressionChild(child_session_id, source),
            tuple(NewMessage(role=row["role"], content=row["content"]) for row in messages), **kwargs)

    def close(self):
        self._backend.close()

    def reopen(self):
        path = self.db_path
        self.close()
        self.__init__(path)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def begin_runtime_epoch(db, **kwargs):
    return db.runtime.begin_epoch(**kwargs)


def admit_session_input(db, **kwargs):
    record, _ = db.admissions.admit(**kwargs)
    return admission_row(record)


def claim_session_input(db, **kwargs):
    return admission_row(db.admissions.claim(**kwargs))


def settle_session_input(db, **kwargs):
    return admission_row(db.admissions.settle(**kwargs))


def recover_session_inputs(db, **kwargs):
    return db.admissions.recover(**kwargs)


def resolve_unknown_session_input(db, *, _captured=None, **kwargs):
    captured = CapturedResult(*_captured) if _captured is not None else None
    return admission_row(db.admissions.resolve_unknown(captured=captured, **kwargs))


def cancel_session_input(db, **kwargs):
    return admission_row(db.admissions.cancel(**kwargs))
