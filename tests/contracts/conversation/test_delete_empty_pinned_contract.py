"""Contract: the delete-empty sweep never removes a pinned chat (#165271).

Runs on every fixture backend; rows are seeded and observed through public protocol operations only.
"""

from __future__ import annotations

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from tests.contracts._scopes import MEDIA_ROOT


def _new(session_id: str, **kwargs) -> NewSession:
    return NewSession(session_id=SessionId(session_id), source="cli", **kwargs)


def test_delete_empty_keeps_pinned_chats(backend, scope_a):
    """Pinned is the durable keep flag: an empty pinned chat, and the empty continuation its pinned segment
    compressed into, survive the delete-empty sweep beside an ordinary empty row it removes."""
    store_a = backend.open(scope_a)
    for sid in ("sess-pin-empty", "sess-pin-root", "sess-plain-empty"):
        store_a.sessions.create(_new(sid))
    store_a.sessions.create(_new("sess-pin-tip", parent_session_id=SessionId("sess-pin-root")))
    store_a.sessions.set_pinned(SessionId("sess-pin-empty"), True)
    store_a.sessions.set_pinned(SessionId("sess-pin-root"), True)
    store_a.sessions.end(SessionId("sess-pin-root"), "compression")
    for sid in ("sess-pin-empty", "sess-pin-tip", "sess-plain-empty"):
        store_a.sessions.end(SessionId(sid), "cli_close")
    assert store_a.sessions.count_empty() == 1
    assert store_a.sessions.delete_empty(media_root=MEDIA_ROOT) == ("sess-plain-empty",)
    for sid in ("sess-pin-empty", "sess-pin-root", "sess-pin-tip"):
        assert store_a.sessions.get(SessionId(sid)) is not None
