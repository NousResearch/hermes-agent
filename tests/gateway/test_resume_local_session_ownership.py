"""Local (CLI/TUI) sessions: ``/resume`` between two sessions of the SAME local user.

Every local ``SessionSource`` keys a session as its own chat (``chat_id`` == session id), so the
IDOR chat_id equality checks can never hold between two different local sessions. The guard then
answered ``belongs to a different user or chat`` for the caller's own sessions on a single-user
machine. Local ownership is the OS account (``user_id``) only; a row without one still fails
closed.
"""

import asyncio
import json

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _local_src(session_id, user_id="uid:0"):
    return SessionSource(platform=Platform.LOCAL, chat_id=session_id, chat_type="dm", user_id=user_id)


def _runner(db=None):
    class _Runner(GatewayRunner):
        persistence = None  # the storage interface handle ``db``, set below

    runner = object.__new__(_Runner)
    runner.config = GatewayConfig()
    runner.persistence = db
    runner._gateway_session_origin_for_id = lambda _sid: None
    runner._resume_caller_is_admin = lambda _source: False
    return runner


def _seed_local_row(db, session_id, user_id="uid:0"):
    origin = _local_src(session_id, user_id=user_id)
    seed_session(db, session_id, "local", user_id=user_id, chat_id=session_id, chat_type="dm",
                 session_key=f"agent:main:local:dm:{session_id}", origin_json=json.dumps(origin.to_dict()))


def test_same_origin_chat_allows_another_local_session_of_the_same_user():
    runner = _runner()
    assert runner._same_origin_chat(_local_src("local-caller"), _local_src("local-target")) is True


def test_same_origin_chat_rejects_another_local_user():
    runner = _runner()
    assert runner._same_origin_chat(_local_src("local-caller", "uid:0"), _local_src("local-target", "uid:1000")) is False


def test_same_origin_chat_rejects_local_rows_without_a_user():
    runner = _runner()
    assert runner._same_origin_chat(_local_src("local-caller", None), _local_src("local-target", None)) is False


def test_persisted_row_proves_owner_for_another_local_session_of_the_same_user():
    runner = _runner()
    row = {"source": "local", "chat_id": "local-target", "chat_type": "dm", "user_id": "uid:0"}
    assert runner._persisted_row_proves_owner(_local_src("local-caller", "uid:0"), row) is True
    assert runner._persisted_row_proves_owner(_local_src("local-caller", "uid:1000"), row) is False


def test_resume_target_allowed_for_a_persisted_local_session(tmp_path):
    db = storage_handle(tmp_path)
    _seed_local_row(db, "local-target")
    runner = _runner(db)
    assert asyncio.run(runner._resume_target_allowed(_local_src("local-caller", "uid:0"), "local-target")) is True
    assert asyncio.run(runner._resume_target_allowed(_local_src("local-caller", "uid:1000"), "local-target")) is False


def test_resume_target_allowed_for_a_live_local_session():
    runner = _runner()
    runner._gateway_session_origin_for_id = lambda _sid: _local_src("local-target", "uid:0")
    assert asyncio.run(runner._resume_target_allowed(_local_src("local-caller", "uid:0"), "local-target")) is True
    assert asyncio.run(runner._resume_target_allowed(_local_src("local-caller", "uid:1000"), "local-target")) is False


def _local_event(text="/resume", session_id="local-caller"):
    from gateway.platforms.event import MessageEvent
    return MessageEvent(text=text, source=_local_src(session_id))


def _listing_runner(db, current_session_id="local-caller"):
    """A bare GatewayRunner wired like tests/gateway/test_resume_command.py's _make_runner, for local."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from gateway.session import build_session_key

    class _Runner(GatewayRunner):
        persistence = None

    runner = object.__new__(_Runner)
    runner.adapters = {}
    runner.config = SimpleNamespace(platforms={})
    runner._voice_mode = {}
    runner._session_db = runner.persistence = db
    runner._running_agents = {}
    runner._is_user_authorized = lambda _source: True
    runner._gateway_session_origin_for_id = lambda _sid: None
    runner._resume_caller_is_admin = lambda _source: False
    entry = MagicMock()
    entry.session_id = current_session_id
    entry.session_key = build_session_key(_local_src(current_session_id))
    store = MagicMock()
    store.get_or_create_session.return_value = entry
    store.load_transcript.return_value = []
    store.switch_session.return_value = entry
    runner.session_store = store
    return runner


def test_bare_resume_lists_another_titled_local_session_of_the_same_user(tmp_path):
    """Bare /resume shows the caller's other local session once the lane filter is lifted for LOCAL."""
    db = storage_handle(tmp_path)
    _seed_local_row(db, "local-caller")
    _seed_local_row(db, "local-other")
    db.sessions.set_title("local-other", "Download queue")

    listing = asyncio.run(_listing_runner(db)._handle_resume_command(_local_event("/resume")))

    assert "Download queue" in listing
    assert "local-other" in listing


def test_bare_resume_listing_hides_another_local_users_session(tmp_path):
    db = storage_handle(tmp_path)
    _seed_local_row(db, "local-caller", user_id="uid:0")
    _seed_local_row(db, "local-other", user_id="uid:1000")
    db.sessions.set_title("local-other", "Someone else's work")

    listing = asyncio.run(_listing_runner(db)._handle_resume_command(_local_event("/resume")))

    assert "Someone else's work" not in listing


def test_resume_listing_number_switches_to_the_local_session(tmp_path):
    db = storage_handle(tmp_path)
    _seed_local_row(db, "local-caller")
    _seed_local_row(db, "local-other")
    db.sessions.set_title("local-other", "Download queue")

    runner = _listing_runner(db)
    reply = asyncio.run(runner._handle_resume_command(_local_event("/resume 1")))

    assert runner.session_store.switch_session.call_args[0][1] == "local-other"
    assert "Download queue" in reply or "local-other" in reply
