"""Tests for gateway/mirror.py — session mirroring."""

import importlib
import json
from unittest.mock import patch, MagicMock

import gateway.mirror as mirror_mod
from gateway.mirror import (
    mirror_to_session,
    _find_session_id,
)
from tests.gateway.fixtures.storage_handles import storage_handle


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


class TestSessionsIndexCrossProfileKeys:
    """#170246: a multiplexed launch index holds other profiles' keys; their ids must not resolve here."""

    @staticmethod
    def _entry(session_id, updated="2026-01-01T00:00:00", session_key=None):
        entry = {"session_id": session_id, "updated_at": updated,
                 "origin": {"platform": "telegram", "chat_id": "C", "thread_id": "1"}}
        if session_key is not None:
            entry["session_key"] = session_key
        return entry

    @staticmethod
    def _use_home(monkeypatch, tmp_path, profile):
        root = tmp_path / "root"
        home = root if profile is None else root / "profiles" / profile
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(mirror_mod, "_SESSIONS_INDEX", mirror_mod._SESSIONS_INDEX_AT_IMPORT)
        return home

    @staticmethod
    def _write(home, data):
        (home / "sessions").mkdir(exist_ok=True)
        (home / "sessions" / "sessions.json").write_text(json.dumps(data), encoding="utf-8")

    def test_foreign_profile_entry_skipped_without_fk_failure(self, tmp_path, monkeypatch):
        from tests.fixtures.storage_read import transcript_rows
        from tests.fixtures.storage_seed import seed_session

        home = self._use_home(monkeypatch, tmp_path, None)
        b_home = home / "profiles" / "b"
        b_home.mkdir(parents=True, exist_ok=True)
        default_db, b_db = storage_handle(home), storage_handle(b_home)
        seed_session(b_db, "sess-b", "telegram", chat_id="C", thread_id="1",
                     session_key="agent:b:telegram:dm:C")
        self._write(home, {"agent:b:telegram:dm:C": self._entry("sess-b")})
        with patch.object(mirror_mod.logger, "warning") as warn:
            assert mirror_to_session("telegram", "C", "hello") is False
        assert warn.call_count == 1
        assert "no session found" in str(warn.call_args)
        assert not transcript_rows(default_db, "sess-b")

    def test_named_profile_distinguishes_own_legacy_main_from_foreign_default_main(self, tmp_path, monkeypatch):
        from tests.fixtures.storage_read import transcript_rows
        from tests.fixtures.storage_seed import seed_session

        default_home = self._use_home(monkeypatch, tmp_path, None)
        default_db = storage_handle(default_home)
        seed_session(default_db, "sess-default", "telegram", chat_id="C", thread_id="1",
                     session_key="agent:main:telegram:dm:C")

        b_home = self._use_home(monkeypatch, tmp_path, "b")
        b_db = storage_handle(b_home)
        # Multiplexed launch profile `b`: default's agent:main: session is absent from b's DB -> skip.
        self._write(b_home, {"agent:main:telegram:dm:C": self._entry("sess-default")})
        with patch.object(mirror_mod.logger, "warning") as warn:
            assert mirror_to_session("telegram", "C", "should-not-write") is False
        assert warn.call_count == 1
        assert "no session found" in str(warn.call_args)
        assert not transcript_rows(b_db, "sess-default")

        # Standalone/legacy profile `b`: agent:main: session exists in b's DB (without routing row) -> mirror succeeds.
        seed_session(b_db, "sess-b-legacy", "telegram")
        self._write(b_home, {"agent:main:telegram:dm:C": self._entry("sess-b-legacy")})
        assert mirror_to_session("telegram", "C", "legacy-hello") is True
        assert any(r["content"] == "legacy-hello" for r in transcript_rows(b_db, "sess-b-legacy"))

    def test_own_and_unprefixed_entries_respect_session_key_owner(self, tmp_path, monkeypatch):
        home = self._use_home(monkeypatch, tmp_path, None)
        self._write(home, {
            "agent:main:telegram:dm:C": self._entry("sess-def"),
            "legacy_foreign": self._entry("sess-b", "2027-01-01T00:00:00", session_key="agent:b:telegram:dm:C"),
        })
        assert _find_session_id("telegram", "C") == "sess-def"

        b_home = self._use_home(monkeypatch, tmp_path, "b")
        self._write(b_home, {
            "agent:b:telegram:dm:C": self._entry("sess-b"),
            "agent:other:telegram:dm:C": self._entry("sess-other", "2027-01-01T00:00:00"),
            "telegram:C": self._entry("sess-legacy", "2025-01-01T00:00:00"),
        })
        assert _find_session_id("telegram", "C") == "sess-b"

    def test_same_chat_prefers_callers_entry_over_newer_foreign(self, tmp_path, monkeypatch):
        home = self._use_home(monkeypatch, tmp_path, None)
        self._write(home, {
            "agent:b:telegram:dm:C": self._entry("sess-b", "2026-06-01T00:00:00"),
            "agent:main:telegram:dm:C": self._entry("sess-def", "2026-01-01T00:00:00"),
        })
        assert _find_session_id("telegram", "C") == "sess-def"

    def test_named_profile_named_main_uses_tilde_namespace(self, tmp_path, monkeypatch):
        home = self._use_home(monkeypatch, tmp_path, "main")
        self._write(home, {
            "agent:main:telegram:dm:C": self._entry("sess-default", "2027-01-01T00:00:00"),
            "agent:main~:telegram:dm:C": self._entry("sess-named-main", "2026-01-01T00:00:00"),
        })
        assert _find_session_id("telegram", "C") == "sess-named-main"

    def test_store_error_on_main_entry_and_unrelated_entries_do_not_abort_lookup(self, tmp_path, monkeypatch):
        from persistence.core.errors import PersistenceError

        b_home = self._use_home(monkeypatch, tmp_path, "b")
        unrelated = {"session_id": "sess-unrelated", "updated_at": "2027-01-01T00:00:00",
                     "origin": {"platform": "telegram", "chat_id": "OTHER", "thread_id": "1"}}
        self._write(b_home, {
            "agent:main:telegram:dm:OTHER": unrelated,
            "agent:main:telegram:dm:C": self._entry("sess-ambiguous", "2027-01-01T00:00:00"),
            "agent:b:telegram:dm:C": self._entry("sess-b", "2026-01-01T00:00:00"),
        })
        probed: list[str] = []

        def _failing_open(_scope):
            probed.append("open")
            raise PersistenceError("busy")

        with patch("persistence_assembly.open_persistence", _failing_open):
            assert _find_session_id("telegram", "C") == "sess-b"
        # 1 open for primary state.db lookup + 1 open for matching agent:main:C only (never OTHER).
        assert len(probed) == 2
