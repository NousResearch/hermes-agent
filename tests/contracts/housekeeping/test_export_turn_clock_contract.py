"""An exported session carries ``turn_started_at`` only while it is active: a process killed mid-turn never clears it."""

import time

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from session_rules.activity import ACTIVE_WINDOW_S

SID = SessionId("s")
EXPORTS = {
    "session": lambda m: m.export_session(SID),
    "lineage": lambda m: m.export_session_lineage(SID).segments[0],
    "all": lambda m: m.export_all()[0],
    "all_compacted": lambda m: m.export_all(include_compacted=True)[0],
}


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    return store


@pytest.mark.parametrize("export", EXPORTS)
@pytest.mark.parametrize("idle, live", [(0, True), (ACTIVE_WINDOW_S - 60, True), (ACTIVE_WINDOW_S + 60, False)])
def test_an_export_times_only_a_running_turn(store, monkeypatch, export, idle, live):
    now = time.time() + 86400
    store.messages.append(SID, NewMessage("user", "hi", timestamp=now - 9000))
    store.sessions.touch_activity(SID, now - idle, description="tool", turn_started_at=now - 5000)
    monkeypatch.setattr(time, "time", lambda: now)
    exported = EXPORTS[export](store.maintenance)
    assert exported.session.turn_started_at == (now - 5000 if live else None)
    # CONTRACT: the rest of the row is the stored one, and every message is there.
    assert (exported.session.last_activity_at, exported.session.last_activity_description) == (now - idle, "tool")
    assert [message.content for message in exported.messages] == ["hi"]
    assert store.sessions.get(SID).turn_started_at == now - 5000  # an export writes nothing


def test_a_fresh_message_counts_as_activity(store, monkeypatch):
    now = time.time() + 86400
    store.sessions.touch_activity(SID, now - 5000, turn_started_at=now - 5000)
    store.messages.append(SID, NewMessage("assistant", "still here", timestamp=now - 10))
    monkeypatch.setattr(time, "time", lambda: now)
    assert {name: export(store.maintenance).session.turn_started_at for name, export in EXPORTS.items()} == dict.fromkeys(EXPORTS, now - 5000)
