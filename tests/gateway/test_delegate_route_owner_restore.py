"""A chat route a delegate child took over before #136225 goes back to the chat's own conversation.

Before #136225 a child's completion re-pinned the chat route onto the child with
``switch_session(key, child, expected_session_id=chat)`` (97a9ae8ee55d, gateway/run_notifications.py
``_resolve_async_delegation_session``), ending the chat's session ``session_switch``. That
``SessionStore`` had no ``_adopt_delegate_row`` (dac92a79b948), so the rows it left carry no
``_chat_adopted`` marker. The route self-heal (6361e7c98d20) moves such a chat off the child, but the
chat's own ended session lost to a fresh one. Real ``GatewayRunner`` + ``SessionStore`` on a temp
profile; the takeover is the real ``switch_session`` call the pre-#136225 resolver made.
"""

from __future__ import annotations

import sqlite3

import pytest

import gateway.run
from tests.fixtures.storage_seed import seed_session


def _taken_over_chat(tmp_path, request, *, resumed_away: bool):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from persistence_assembly import store_location

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    request.addfinalizer(runner.close_all_session_db_handles)
    request.addfinalizer(runner.session_store.close_all_db_handles)
    store = runner.session_store
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="owner-chat", chat_type="dm", user_id="u1")
    chat = store.get_or_create_session(source)
    db = store.persistence
    child = seed_session(db, "worker-0", "subagent", parent_session_id=chat.session_id,
                         model_config={"_delegate_from": chat.session_id})
    route_owner = chat.session_id
    if resumed_away:
        # The user /resumed another conversation of this chat while the child ran.
        route_owner = seed_session(db, "other-chat", "telegram", session_key=chat.session_key)
        assert store.switch_session(chat.session_key, route_owner, expected_session_id=chat.session_id)
    assert store.switch_session(chat.session_key, child, expected_session_id=route_owner)
    with sqlite3.connect(store_location(db.scope)) as conn:  # the pre-dac92a79b948 row: no adoption marker
        conn.execute("UPDATE sessions SET model_config=json_remove(model_config, '$._chat_adopted') WHERE id=?",
                     (child,))
    return runner, source, chat.session_id, child


@pytest.mark.parametrize("case", ["live", "restart_child_ended", "resumed_away"])
def test_taken_over_route_returns_to_its_chat_session(tmp_path, request, case):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope

    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request, resumed_away=case == "resumed_away")
        db = runner.session_store.persistence
        if case == "restart_child_ended":
            db.sessions.end(child, "agent_close")
            runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
            request.addfinalizer(runner.close_all_session_db_handles)
            request.addfinalizer(runner.session_store.close_all_db_handles)
        child_before = db.sessions.get(child)
        routed = runner.session_store.get_or_create_session(source).session_id
        if case == "resumed_away":
            # The chat was on another conversation when the child took it: unprovable, fresh as before.
            assert routed not in {chat, child, "other-chat"}
            assert db.sessions.get(chat).end_reason == "session_switch"
        else:
            assert routed == chat
            assert db.sessions.get(chat).ended_at is None
        child_after = db.sessions.get(child)
        assert (child_after.ended_at, child_after.end_reason) == (child_before.ended_at, child_before.end_reason)


def test_failed_owner_proof_keeps_the_route_for_a_retry(tmp_path, request, monkeypatch):
    """A store failure while proving the owner must not fork the chat into a fresh session."""
    from gateway.run import _profile_runtime_scope
    from persistence.core.errors import TransientStoreError

    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request, resumed_away=False)
        store = runner.session_store
        sessions = store.persistence.sessions
        real_list = sessions.list_sessions
        failures = [TransientStoreError("database is locked")]

        def flaky_list(*args, **kwargs):
            if failures:
                raise failures.pop()
            return real_list(*args, **kwargs)

        monkeypatch.setattr(sessions, "list_sessions", flaky_list)
        with pytest.raises(TransientStoreError):
            store.get_or_create_session(source)
        assert store.peek_session_id(store._generate_session_key(source)) == child
        assert store.get_or_create_session(source).session_id == chat
