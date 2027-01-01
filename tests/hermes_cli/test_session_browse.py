"""Tests for the interactive session browser (`hermes sessions browse`).

Covers:
- _session_browse_picker logic (curses mocked, fallback tested)
- cmd_sessions 'browse' action integration
- Argument parser registration
"""

import time
from unittest.mock import MagicMock, patch

import pytest


from hermes_cli.sessions_cmd_browse import _session_browse_picker


# ─── Sample session data ──────────────────────────────────────────────────────

def _make_sessions(n=5):
    """Generate a list of fake rich-session dicts."""
    now = time.time()
    sessions = []
    for i in range(n):
        sessions.append({
            "id": f"20260308_{i:06d}_abcdef",
            "source": "cli" if i % 2 == 0 else "telegram",
            "model": "test/model",
            "title": f"Session {i}" if i % 3 != 0 else None,
            "preview": f"Hello from session {i}",
            "last_active": now - i * 3600,
            "started_at": now - i * 3600 - 60,
            "message_count": (i + 1) * 5,
        })
    return sessions


SAMPLE_SESSIONS = _make_sessions(5)


# ─── _session_browse_picker ──────────────────────────────────────────────────

class TestSessionBrowsePicker:
    """Tests for the _session_browse_picker function."""

    def test_empty_sessions_returns_none(self, capsys):
        result = _session_browse_picker([])
        assert result is None
        assert "No sessions found" in capsys.readouterr().out


    def test_fallback_mode_valid_selection(self):
        """When curses is unavailable, fallback numbered list should work."""
        sessions = _make_sessions(3)

        # Mock curses import to fail, forcing fallback
        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "curses":
                raise ImportError("no curses")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            with patch("builtins.input", return_value="2"):
                result = _session_browse_picker(sessions)

        assert result == sessions[1]["id"]


    def test_fallback_shows_preview_when_no_title(self, capsys):
        """When no title, show preview."""
        sessions = [{
            "id": "test_002",
            "source": "cli",
            "title": None,
            "preview": "Hello world test message",
            "last_active": time.time(),
        }]

        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "curses":
                raise ImportError("no curses")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            with patch("builtins.input", return_value="q"):
                _session_browse_picker(sessions)

        output = capsys.readouterr().out
        assert "Hello world test message" in output


# ─── Curses-based picker (mocked curses) ────────────────────────────────────

@pytest.mark.platforms("linux")
class TestCursesBrowse:
    """Tests for the curses-based interactive picker via simulated key sequences."""

    def _run_with_keys(self, sessions, key_sequence):
        """Simulate running the curses picker with a given key sequence."""

        class FakeStdscr:
            def __init__(self, keys):
                self.keys = list(keys)
                self.timeout_ms = -1
                self.clear = MagicMock()
                self.refresh = MagicMock()
                self.addnstr = MagicMock()
                self.addstr = MagicMock()

            def getmaxyx(self):
                return (30, 120)

            def getch(self):
                if self.timeout_ms > 0:
                    return self.keys.pop(0) if self.keys else -1
                if not self.keys:
                    raise StopIteration
                return self.keys.pop(0)

            def timeout(self, ms):
                self.timeout_ms = ms

        mock_stdscr = FakeStdscr(key_sequence)

        # Capture what curses.wrapper receives and call it with our mock
        with patch("curses.wrapper") as mock_wrapper:
            # When wrapper is called, invoke the function with our mock stdscr
            def run_inner(func):
                try:
                    func(mock_stdscr)
                except StopIteration:
                    pass  # key sequence exhausted

            mock_wrapper.side_effect = run_inner
            with patch("curses.curs_set"), patch("curses.ungetch", side_effect=lambda k: mock_stdscr.keys.insert(0, k)):
                with patch("curses.has_colors", return_value=False):
                    return _session_browse_picker(sessions)

    def test_raw_csi_down_then_enter_selects_second(self):
        sessions = _make_sessions(3)
        result = self._run_with_keys(sessions, [27, ord("["), ord("B"), 10])
        assert result == sessions[1]["id"]

    def test_quick_double_escape_clears_filter_then_exits(self):
        """Two Esc presses inside the escape-sequence window are two keypresses, not one sequence."""
        sessions = _make_sessions(3)
        result = self._run_with_keys(sessions, [ord("2"), 27, 27, -1, 10])  # -1: nothing follows
        assert result is None


    def test_type_to_filter_then_enter(self):
        """Typing characters filters the list, Enter selects from filtered."""
        sessions = [
            {"id": "s1", "source": "cli", "title": "Alpha project", "preview": "", "last_active": time.time()},
            {"id": "s2", "source": "cli", "title": "Beta project", "preview": "", "last_active": time.time()},
            {"id": "s3", "source": "cli", "title": "Gamma project", "preview": "", "last_active": time.time()},
        ]
        # Type "Beta" then Enter — should select s2
        keys = [ord(c) for c in "Beta"] + [10]
        result = self._run_with_keys(sessions, keys)
        assert result == "s2"


# ─── Argument parser registration ──────────────────────────────────────────

class TestSessionBrowseArgparse:
    """Verify the production ``sessions browse`` parser registration."""

    def _parse_browse(self, argv):
        import argparse
        from hermes_cli.subcommands.sessions import build_sessions_parser

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command")
        build_sessions_parser(subparsers, cmd_sessions=lambda *a, **k: None)
        return parser.parse_args(["sessions", "browse", *argv])

    def test_browse_default_limit_is_500(self):
        args = self._parse_browse([])
        assert args.sessions_action == "browse"
        assert args.limit == 500

        args = self._parse_browse(["--limit", "42"])
        assert args.limit == 42

    def test_browse_exclude_source_is_repeatable(self):
        """--exclude-source appends on the real production parser: absent -> None, repeated -> all values."""
        assert self._parse_browse([]).exclude_source is None
        assert self._parse_browse(["--exclude-source", "telegram"]).exclude_source == ["telegram"]
        assert self._parse_browse(
            ["--exclude-source", "telegram", "--exclude-source", "discord"]
        ).exclude_source == ["telegram", "discord"]


# ─── Integration: cmd_sessions browse action ────────────────────────────────


# ─── Edge cases ──────────────────────────────────────────────────────────────

class TestEdgeCases:
    """Edge case handling for the session browser."""


    def test_relative_time_formatting(self, capsys):
        """Verify various time deltas format correctly."""
        now = time.time()
        sessions = [
            {"id": "recent", "source": "cli", "title": None, "preview": "just now test", "last_active": now},
            {"id": "hour_ago", "source": "cli", "title": None, "preview": "hour ago test", "last_active": now - 7200},
            {"id": "days_ago", "source": "cli", "title": None, "preview": "days ago test", "last_active": now - 259200},
        ]

        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "curses":
                raise ImportError("no curses")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            with patch("builtins.input", return_value="q"):
                _session_browse_picker(sessions)

        output = capsys.readouterr().out
        assert "just now" in output
        assert "2h ago" in output
        assert "3d ago" in output
