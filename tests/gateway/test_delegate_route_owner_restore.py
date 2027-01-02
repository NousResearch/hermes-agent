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


def _taken_over_chat(tmp_path, request, *, resumed: str = ""):
    """The chat's route, taken over by its delegate child. ``resumed`` ("newer"/"older"): the user had
    /resumed another conversation of the chat while the child ran, so the takeover came from that one."""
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
    if resumed:
        route_owner = seed_session(db, "other-chat", "telegram", session_key=chat.session_key)
        if resumed == "older":
            with sqlite3.connect(store_location(db.scope)) as conn:
                conn.execute("UPDATE sessions SET started_at=started_at-3600 WHERE id=?", (route_owner,))
            db.sessions.end(route_owner, "agent_close")
        assert store.switch_session(chat.session_key, route_owner, expected_session_id=chat.session_id)
    assert store.switch_session(chat.session_key, child, expected_session_id=route_owner)
    with sqlite3.connect(store_location(db.scope)) as conn:  # the pre-dac92a79b948 row: no adoption marker
        conn.execute("UPDATE sessions SET model_config=json_remove(model_config, '$._chat_adopted') WHERE id=?",
                     (child,))
    return runner, source, chat.session_id, child


@pytest.mark.parametrize("case", ["live", "restart_child_ended", "setting_during_reopen", "resumed_newer",
                                  "resumed_older", "suspended"])
def test_taken_over_route_returns_to_its_chat_session(tmp_path, request, case, caplog, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope

    resumed = case.removeprefix("resumed_") if case.startswith("resumed_") else ""
    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request, resumed=resumed)
        store = runner.session_store
        key = store._generate_session_key(source)
        override = {"model": "custom/model", "provider": "openrouter"}
        store.set_model_override(key, override)
        assert store.set_session_yolo(key, True)
        if case == "suspended":
            assert store.suspend_session(key)
        db = store.persistence
        if case == "setting_during_reopen":
            # A /model the user saves while the owner row is being reopened must survive the hand-back.
            override = {"model": "newer/model", "provider": "openrouter"}
            real_reopen = db.sessions.reopen

            def reopen_racing_a_model_change(session_id):
                store.set_model_override(key, override)
                real_reopen(session_id)

            monkeypatch.setattr(db.sessions, "reopen", reopen_racing_a_model_change)
        chat_end = db.sessions.get(chat).ended_at
        if case == "restart_child_ended":
            db.sessions.end(child, "agent_close")
            runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
            request.addfinalizer(runner.close_all_session_db_handles)
            request.addfinalizer(runner.session_store.close_all_db_handles)
        child_before = db.sessions.get(child)
        routed = runner.session_store.get_or_create_session(source)
        if resumed or case == "suspended":
            # The chat was on another conversation when the child took it, or the route was suspended:
            # a fresh session as before, and the chat's row keeps the takeover's stamp.
            assert routed.session_id not in {chat, child, "other-chat"}
            assert (db.sessions.get(chat).ended_at, db.sessions.get(chat).end_reason) == (chat_end, "session_switch")
            assert "handed back" not in caplog.text
        else:
            # The same route entry, retargeted: the chat keeps its model override and /yolo.
            assert routed.session_id == chat
            assert (routed.model_override, routed.yolo) == (override, True)
            assert db.sessions.get(chat).ended_at is None
        child_after = db.sessions.get(child)
        if case != "suspended":  # a suspension ends the route's session, the child's here (main's reset)
            assert (child_after.ended_at, child_after.end_reason) == (child_before.ended_at, child_before.end_reason)


@pytest.mark.parametrize("case", ["marked_child_restart", "stop_during_reopen"])
def test_handed_back_route_carries_none_of_the_childs_turn_state(tmp_path, request, case, monkeypatch):
    """The hand-back keeps the route's settings, not the child's turn: a crash-left active-turn marker
    must not resume the chat at startup, and a /stop landing while the owner row reopens must not
    end the chat's restored conversation on its next message."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope

    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request)
        store = runner.session_store
        key = store._generate_session_key(source)
        db = store.persistence
        if case == "marked_child_restart":
            assert store.mark_turn_active(key)  # the child's turn, left marked by a crash
            db.sessions.end(child, "agent_close")
            runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
            request.addfinalizer(runner.close_all_session_db_handles)
            request.addfinalizer(runner.session_store.close_all_db_handles)
            store = runner.session_store
            assert store.peek_session_id(key) == chat  # startup prune handed the route back
            assert store.recover_interrupted_turns() == 0
        else:
            real_reopen = db.sessions.reopen

            def reopen_racing_a_stop(session_id):
                assert store.suspend_session(key)  # /stop, while the route still names the child
                real_reopen(session_id)

            monkeypatch.setattr(db.sessions, "reopen", reopen_racing_a_stop)
            assert store.get_or_create_session(source).session_id == chat
            monkeypatch.setattr(db.sessions, "reopen", real_reopen)
        routed = store.get_or_create_session(source)
        assert (routed.session_id, routed.resume_pending, routed.suspended) == (chat, False, False)
        assert db.sessions.get(chat).ended_at is None


@pytest.mark.parametrize("seam", ["child_read", "key_listing"])
def test_failed_owner_proof_keeps_the_route_for_a_retry(tmp_path, request, monkeypatch, seam):
    """A store failure while proving the owner must not fork the chat into a fresh session."""
    from gateway.run import _profile_runtime_scope
    from persistence.core.errors import TransientStoreError

    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request)
        store = runner.session_store
        sessions = store.persistence.sessions
        real_get, real_list = sessions.get, sessions.list_sessions
        child_reads, failed = [], []

        def flaky_get(session_id):
            # The route self-heal reads the child first; the proof's own read of it is the second.
            if session_id == child:
                child_reads.append(session_id)
                if seam == "child_read" and len(child_reads) == 2:
                    failed.append(seam)
                    raise TransientStoreError("database is locked")
            return real_get(session_id)

        def flaky_list(*args, **kwargs):
            if seam == "key_listing" and not failed:
                failed.append(seam)
                raise TransientStoreError("database is locked")
            return real_list(*args, **kwargs)

        monkeypatch.setattr(sessions, "get", flaky_get)
        monkeypatch.setattr(sessions, "list_sessions", flaky_list)
        with pytest.raises(TransientStoreError):
            store.get_or_create_session(source)
        assert failed == [seam]
        assert store.peek_session_id(store._generate_session_key(source)) == child
        assert store.get_or_create_session(source).session_id == chat


def test_transient_reopen_failure_at_cold_load_keeps_route_for_the_hand_back(tmp_path, request, monkeypatch):
    """A store failure reopening the chat's row during the startup hand-back must not leave the loaded
    index on that still-ended row (the next message would fork a fresh chat): the route stays on the
    child, as state.db has it, and the next message hands it back."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from persistence.core.errors import TransientStoreError

    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request)
        key = runner.session_store._generate_session_key(source)
        runner.session_store.persistence.sessions.end(child, "agent_close")
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        request.addfinalizer(runner.close_all_session_db_handles)
        request.addfinalizer(runner.session_store.close_all_db_handles)
        store = runner.session_store
        assert not store._loaded
        sessions = store.persistence.sessions
        real_reopen, failed = sessions.reopen, []

        def flaky_reopen(session_id):
            if not failed:
                failed.append(session_id)
                raise TransientStoreError("database is locked")
            return real_reopen(session_id)

        monkeypatch.setattr(sessions, "reopen", flaky_reopen)
        store._ensure_loaded()  # the cold load's hand-back hits the failure
        assert failed == [chat]
        assert store._loaded
        assert store.peek_session_id(key) == child
        routed = store.get_or_create_session(source)
        assert routed.session_id == chat
        assert sessions.get(chat).ended_at is None


def test_failed_cold_load_reopen_keeps_settings_changed_while_it_ran(tmp_path, request, monkeypatch):
    """The startup hand-back publishes the route on the chat session before its row reopens: a /model
    or /yolo saved meanwhile lands on that entry, and undoing the hand-back after a failed reopen
    puts the route back on the child without dropping them. The owner's still-ended row must not
    read as ended while the reopen runs."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from persistence.core.errors import TransientStoreError

    with _profile_runtime_scope(tmp_path):
        runner, source, chat, child = _taken_over_chat(tmp_path, request)
        key = runner.session_store._generate_session_key(source)
        runner.session_store.persistence.sessions.end(child, "agent_close")
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        request.addfinalizer(runner.close_all_session_db_handles)
        request.addfinalizer(runner.session_store.close_all_db_handles)
        store = runner.session_store
        sessions = store.persistence.sessions
        real_reopen, seen = sessions.reopen, []
        override = {"model": "newer/model", "provider": "openrouter"}

        def reopen_failing_after_a_setting(session_id):
            if not seen:
                seen.append((store.peek_session_id(key), session_id in store._rows_pending,
                             store._is_session_ended_in_db(session_id, key)))
                store.set_model_override(key, override)
                assert store.set_session_yolo(key, True)
                raise TransientStoreError("database is locked")
            return real_reopen(session_id)

        monkeypatch.setattr(sessions, "reopen", reopen_failing_after_a_setting)
        store._ensure_loaded()
        assert seen == [(chat, True, False)]
        assert chat not in store._rows_pending
        assert store.peek_session_id(key) == child
        assert (store.get_model_override(key), store._entries[key].yolo) == (override, True)
        routed = store.get_or_create_session(source)
        assert (routed.session_id, routed.model_override, routed.yolo) == (chat, override, True)
