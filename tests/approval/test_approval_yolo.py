"""The session /yolo contract every surface shares (``approval.yolo``): a toggle persists before it flips
the live flag, a fresh process re-arms it from the stored copy, a row created after the toggle records it, and a
continuation row created with it carries it to the new key."""

import pytest

from persistence.conversation.sessions import session_yolo_enabled
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from approval import gate as approval
from approval.yolo import restore_session_yolo, toggle_session_yolo, transfer_session_yolo, with_session_yolo


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    database = open_persistence(profile_scope(home=tmp_path))
    yield database
    for key in ("s1", "s2"):
        approval.clear_session(key)
    database.close()


def test_toggle_restore_and_rotation_round_trip_through_the_row(db):
    # Toggled before the row exists: the lazily created row records it.
    assert toggle_session_yolo("s1", persist=lambda on: db.sessions.set_yolo("s1", on)) is True
    seed_session(db, "s1", "cli", model_config=with_session_yolo({"max_iterations": 5}, "s1"))
    approval.clear_session("s1")  # a new process: the in-memory set starts empty
    assert restore_session_yolo("s1", session_yolo_enabled(session_row(db, "s1")["model_config"])) is True
    assert approval.is_session_yolo_enabled("s1")

    # A rotation's continuation row is created carrying the live flag, which then moves to the new key.
    seed_session(db, "s2", "cli", model_config=with_session_yolo({}, "s1"), parent_session_id="s1")
    transfer_session_yolo("s1", "s2")
    assert approval.is_session_yolo_enabled("s2") and not approval.is_session_yolo_enabled("s1")
    approval.clear_session("s2")
    assert restore_session_yolo("s2", session_yolo_enabled(session_row(db, "s2")["model_config"])) is True

    # After a restart only the stored copy is ON; a toggle switches it OFF and the OFF persists.
    approval.clear_session("s2")
    assert toggle_session_yolo("s2", persisted=True, persist=lambda on: db.sessions.set_yolo("s2", on)) is False
    assert not session_yolo_enabled(session_row(db, "s2")["model_config"])
    assert restore_session_yolo("s2", False) is False and not approval.is_session_yolo_enabled("s2")

    # A failing write never blocks the live flip; a frozen process --yolo is never mirrored into the session set.
    def broken(_on):
        raise OSError("disk full")
    assert toggle_session_yolo("s2", persist=broken) is True and approval.is_session_yolo_enabled("s2")
    approval.clear_session("s2")
    approval._YOLO_MODE_FROZEN = True
    try:
        assert restore_session_yolo("s2", True) is False and not approval.is_session_yolo_enabled("s2")
    finally:
        approval._YOLO_MODE_FROZEN = False
