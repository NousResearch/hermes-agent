"""The shared session-record factory of ``tests/contracts/_records.py`` builds the record a backend returns for a fresh session, field by field, on every backend."""

from __future__ import annotations

from dataclasses import fields

from persistence import SessionId
from persistence.conversation.sessions import NewSession, SessionRecord
from tests.contracts._records import session_record


def test_factory_equals_a_created_session_field_by_field(backend, scope_a):
    store = backend.open(scope_a)
    sid = SessionId("sess")
    store.sessions.create(NewSession(session_id=sid, source="cli"))
    stored = store.sessions.get(sid)
    built = session_record(started_at=stored.started_at, profile_name=stored.profile_name)
    for f in fields(SessionRecord):
        assert getattr(built, f.name) == getattr(stored, f.name), f.name
    assert built == stored
