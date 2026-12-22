"""Tests for gateway/mirror.py — session mirroring."""

import importlib
import json
import sqlite3
from unittest.mock import call, patch, MagicMock

import gateway.mirror as mirror_mod
from gateway.mirror import (
    mirror_to_session,
    _find_session_id,
)


def _fake_open_persistence(store, released):
    """``open_persistence`` stand-in: a real handle bound to ``store`` whose release is recorded."""
    from persistence_assembly import Persistence, profile_scope

    return lambda scope: Persistence(profile_scope(), read_only=False, bind=lambda: store,
                                     release=lambda: released.append(store))


def _setup_sessions(tmp_path, sessions_data):
    """Helper to write a fake sessions.json and patch module-level paths."""
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    index_file = sessions_dir / "sessions.json"
    index_file.write_text(json.dumps(sessions_data), encoding="utf-8")
    return sessions_dir, index_file


class TestFindSessionId:
    def test_finds_matching_session(self, tmp_path):
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "agent:main:telegram:dm": {
                "session_id": "sess_abc",
                "origin": {"platform": "telegram", "chat_id": "12345"},
                "updated_at": "2026-01-01T00:00:00",
            }
        })

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file):
            result = _find_session_id("telegram", "12345")

        assert result == "sess_abc"

    def test_returns_most_recent(self, tmp_path):
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "old": {
                "session_id": "sess_old",
                "origin": {"platform": "telegram", "chat_id": "12345"},
                "updated_at": "2026-01-01T00:00:00",
            },
            "new": {
                "session_id": "sess_new",
                "origin": {"platform": "telegram", "chat_id": "12345"},
                "updated_at": "2026-02-01T00:00:00",
            },
        })

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file):
            result = _find_session_id("telegram", "12345")

        assert result == "sess_new"

    def test_thread_id_disambiguates_same_chat(self, tmp_path):
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "topic_a": {
                "session_id": "sess_topic_a",
                "origin": {"platform": "telegram", "chat_id": "-1001", "thread_id": "10"},
                "updated_at": "2026-01-01T00:00:00",
            },
            "topic_b": {
                "session_id": "sess_topic_b",
                "origin": {"platform": "telegram", "chat_id": "-1001", "thread_id": "11"},
                "updated_at": "2026-02-01T00:00:00",
            },
        })

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file):
            result = _find_session_id("telegram", "-1001", thread_id="10")

        assert result == "sess_topic_a"


class TestMirrorToSession:


    def test_successful_mirror_uses_user_id_for_group_session(self, tmp_path):
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "alice": {
                "session_id": "sess_alice",
                "origin": {"platform": "telegram", "chat_id": "-1001", "user_id": "alice"},
                "updated_at": "2026-01-01T00:00:00",
            },
            "bob": {
                "session_id": "sess_bob",
                "origin": {"platform": "telegram", "chat_id": "-1001", "user_id": "bob"},
                "updated_at": "2026-02-01T00:00:00",
            },
        })

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file), \
             patch("gateway.mirror._append_to_sqlite") as mock_sqlite:
            result = mirror_to_session(
                "telegram",
                "-1001",
                "Hello group!",
                source_label="cli",
                user_id="alice",
            )

        assert result is True
        mock_sqlite.assert_called_once()
        assert mock_sqlite.call_args[0][0] == "sess_alice"

    def test_no_matching_session(self, tmp_path):
        sessions_dir, index_file = _setup_sessions(tmp_path, {})

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file):
            result = mirror_to_session("telegram", "99999", "Hello!")

        assert result is False


    def test_failed_sqlite_write_reports_false(self, tmp_path):
        """A mirror whose transcript write raises must not report success (#10130)."""
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "dm": {
                "session_id": "sess_dm",
                "origin": {"platform": "telegram", "chat_id": "123"},
                "updated_at": "2026-01-01T00:00:00",
            },
        })
        broken_db = MagicMock()
        broken_db.routing.session_for_origin.return_value = None  # resolve via sessions.json
        broken_db.messages.append.side_effect = OSError("disk full")

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file), \
             patch("persistence_assembly.open_persistence", _fake_open_persistence(broken_db, [])):
            result = mirror_to_session("telegram", "123", "Hello!")

        assert result is False
        broken_db.messages.append.assert_called_once()

    def test_cross_profile_session_uses_owning_state_db(self, tmp_path):
        """A stale launch-profile index must not send a secondary session to the launch DB."""
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "dm": {
                "session_id": "sess_hawk",
                "origin": {"platform": "discord", "chat_id": "1512314843611402270"},
                "updated_at": "2026-09-20T17:34:14",
            },
        })
        lookup_store = MagicMock()
        lookup_store.routing.session_for_origin.return_value = None  # resolve via sessions.json
        ambient_store = MagicMock()
        ambient_store.sessions.get.return_value = None  # launch profile does not own it
        hawk_store = MagicMock()
        hawk_store.sessions.get.return_value = object()
        hawk_path = tmp_path / "profiles" / "hawk" / "state.db"
        opened = [lookup_store, ambient_store, hawk_store]
        released = []

        def fake_open(scope):
            return _fake_open_persistence(opened.pop(0), released)(scope)

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file), \
             patch.object(mirror_mod, "_session_owner_db", return_value=hawk_path) as owner, \
             patch("persistence_assembly.open_persistence", side_effect=fake_open):
            result = mirror_to_session("discord", "1512314843611402270", "Delivered")

        assert result is True
        owner.assert_called_once()
        ambient_store.messages.append.assert_not_called()
        hawk_store.messages.append.assert_called_once()
        session_arg, new_message = hawk_store.messages.append.call_args[0]
        assert session_arg == "sess_hawk"
        assert new_message.role == "assistant" and new_message.content == "Delivered"
        assert released == [lookup_store, ambient_store, hawk_store]

    def test_missing_or_ambiguous_session_owner_fails_closed(self, tmp_path):
        sessions_dir, index_file = _setup_sessions(tmp_path, {
            "dm": {
                "session_id": "sess_stale",
                "origin": {"platform": "discord", "chat_id": "123"},
                "updated_at": "2026-09-20T17:34:14",
            },
        })
        lookup_store = MagicMock()
        lookup_store.routing.session_for_origin.return_value = None
        ambient_store = MagicMock()
        ambient_store.sessions.get.return_value = None
        opened = [lookup_store, ambient_store]

        def fake_open(scope):
            return _fake_open_persistence(opened.pop(0), [])(scope)

        with patch.object(mirror_mod, "_SESSIONS_DIR", sessions_dir), \
             patch.object(mirror_mod, "_SESSIONS_INDEX", index_file), \
             patch.object(mirror_mod, "_session_owner_db", return_value=None), \
             patch("persistence_assembly.open_persistence", side_effect=fake_open):
            result = mirror_to_session("discord", "123", "Delivered")

        assert result is False
        ambient_store.messages.append.assert_not_called()


class TestAppendToSqlite:
    def test_connection_is_released_after_use(self, tmp_path):
        """Verify _append_to_sqlite releases the shared store handle."""
        from gateway.mirror import _append_to_sqlite
        mock_db = MagicMock()
        released = []

        with patch("persistence_assembly.open_persistence", _fake_open_persistence(mock_db, released)):
            _append_to_sqlite("sess_1", {"role": "assistant", "content": "hello"})

        mock_db.messages.append.assert_called_once()
        assert released == [mock_db], (
            "the shared handle must be released exactly once after use"
        )


class TestSessionOwnerDb:
    @staticmethod
    def _state_db(path, session_id):
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO sessions (id) VALUES (?)", (session_id,))

    def test_returns_unique_named_profile_owner(self, tmp_path):
        hawk = tmp_path / "profiles" / "hawk" / "state.db"
        self._state_db(hawk, "sess_hawk")

        with patch("hermes_constants.get_default_hermes_root", return_value=tmp_path):
            assert mirror_mod._session_owner_db("sess_hawk") == hawk

    def test_refuses_duplicate_session_ownership(self, tmp_path):
        self._state_db(tmp_path / "profiles" / "hawk" / "state.db", "sess_duplicate")
        self._state_db(tmp_path / "profiles" / "mason" / "state.db", "sess_duplicate")

        with patch("hermes_constants.get_default_hermes_root", return_value=tmp_path):
            assert mirror_mod._session_owner_db("sess_duplicate") is None


class TestSessionsIndexProfileScoping:
    """#112844: the fallback index must follow the active profile, not the launch one."""

    @staticmethod
    def _write_index(home, session_id):
        d = home / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        (d / "sessions.json").write_text(json.dumps({
            "agent:main:telegram:dm": {
                "session_id": session_id,
                "origin": {"platform": "telegram", "chat_id": "12345"},
                "updated_at": "2026-01-01T00:00:00",
            }
        }), encoding="utf-8")

    def test_fallback_follows_active_profile_home(self, tmp_path, monkeypatch):
        """A profile switched in after import must be read, not the launch profile's index.

        The module captures ``sessions.json`` under the home that was live at import. Under the
        multiplexed gateway one process serves every profile, so a lookup for another profile
        must not resolve against the launch profile's index and return its session id.
        """
        launch_home, active_home = tmp_path / "launch", tmp_path / "active"
        self._write_index(launch_home, "sess_launch")
        self._write_index(active_home, "sess_active")

        # Re-import the module with the launch home live: this is the import-time capture.
        monkeypatch.setenv("HERMES_HOME", str(launch_home))
        importlib.reload(mirror_mod)
        try:
            # A request for a different profile is now served by the same process.
            monkeypatch.setenv("HERMES_HOME", str(active_home))
            assert mirror_mod._find_session_id("telegram", "12345") == "sess_active"
        finally:
            monkeypatch.undo()
            importlib.reload(mirror_mod)

    def test_patched_constant_still_wins(self, tmp_path, monkeypatch):
        """Tests that patch ``_SESSIONS_INDEX`` keep overriding the live home."""
        patched = tmp_path / "patched"
        self._write_index(patched, "sess_patched")

        monkeypatch.setattr(mirror_mod, "_SESSIONS_INDEX", patched / "sessions" / "sessions.json")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "elsewhere"))

        assert mirror_mod._find_session_id("telegram", "12345") == "sess_patched"
def test_cross_profile_mirror_writes_to_owning_real_sqlite_store(tmp_path, monkeypatch):
    """Real SQLite E2E: mirroring a secondary profile's session under the launch scope
    succeeds against the owning profile's state.db instead of failing with SessionRowMissing."""
    import sqlite3

    from gateway.mirror import _append_to_sqlite
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    launch_home = tmp_path / "hermes"
    secondary_home = launch_home / "profiles" / "secondary"
    launch_home.mkdir(parents=True)
    secondary_home.mkdir(parents=True)

    with open_persistence(profile_scope(home=launch_home)) as launch_store:
        launch_store.sessions.create(NewSession(session_id="sess_launch", source="discord"))
    with open_persistence(profile_scope(home=secondary_home)) as secondary_store:
        secondary_store.sessions.create(NewSession(session_id="sess_secondary", source="discord"))

    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: launch_home)

    _append_to_sqlite("sess_secondary", {"role": "assistant", "content": "mirrored reply"})

    with sqlite3.connect(launch_home / "state.db") as conn:
        assert conn.execute("SELECT session_id, content FROM messages").fetchall() == []
    with sqlite3.connect(secondary_home / "state.db") as conn:
        assert conn.execute("SELECT session_id, content FROM messages").fetchall() == [
            ("sess_secondary", "mirrored reply")
        ]
