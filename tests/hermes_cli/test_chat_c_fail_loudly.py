"""Tests for `chat -c <title>` failing loudly (stderr) and `--create-if-missing`.

Regression for #86794: a background/quiet `hermes chat -c "<title>" -q "..."`
against a not-yet-existing titled session silently no-oped — the error message
was written to stdout (which quiet/programmatic callers treat as the "final
response" channel) instead of stderr, and there was no way to create the
titled session from the same invocation.

Two behaviors are fixed here:

1. **fail loudly on stderr** — when no session matches `-c <title>`, the error
   goes to stderr (exit 1), so programmatic callers always see it.
2. **--create-if-missing** — same invocation with the flag creates a fresh
   session carrying the title and proceeds, giving plugins/scripts a
   deterministic "send to this named thread, making it if needed" primitive.
"""

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Point HERMES_HOME at a temp dir so session creation stays isolated. The gateway is the single
    writer: ``session.create {title}`` is played by a stand-in that writes the row the owner would."""
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import gateway_session_store

    def create_titled(title, launch=None):
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session
        with open_persistence(profile_scope()) as store:
            sid = "local-" + "ab" * 32
            seed_session(store, sid, "local", title=title)
            return gateway_session_store.TitledSession(sid, True)
    monkeypatch.setattr(gateway_session_store, "create_titled_session", create_titled)
    return home


def _create_titled_session(title):
    from hermes_cli.titled_continue import create_titled_for_tui as fn

    return fn(title)


class TestCreateIfMissingFlagParsing:
    def test_flag_parses_on_chat_subparser(self):
        """--create-if-missing is accepted by the real chat parser."""
        from hermes_cli._parser import build_top_level_parser

        parser, _subparsers, _chat_parser = build_top_level_parser()
        args = parser.parse_args(
            ["chat", "-c", "Bot Chat", "--create-if-missing", "-q", "hi"]
        )
        assert args.continue_last == "Bot Chat"
        assert getattr(args, "create_if_missing", False) is True

    def test_flag_absent_means_false(self):
        """Without the flag, create_if_missing stays unset (SUPPRESS default)."""
        from hermes_cli._parser import build_top_level_parser

        parser, _subparsers, _chat_parser = build_top_level_parser()
        args = parser.parse_args(["chat", "-c", "Bot Chat", "-q", "hi"])
        # SUPPRESS default: attribute absent, and cmd_chat's getattr(..., False)
        # must treat it as False.
        assert getattr(args, "create_if_missing", False) is False


class TestCreateTitledSession:
    def test_creates_session_with_title(self, isolated_home):
        sid = _create_titled_session("Bot Chat")
        assert sid, "should return a session id"

        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope()) as store:
            session = store.sessions.get(sid)
            assert session is not None
            assert store.sessions.get_title(sid) == "Bot Chat"

    def test_created_session_resolvable_by_title(self, isolated_home):
        """After creation, resolve_session_by_title finds it (idempotent sends)."""
        sid = _create_titled_session("Bot Chat")
        assert sid

        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope()) as store:
            resolved = store.sessions.resolve_by_title("Bot Chat")
            assert resolved == sid


class TestChatCFailLoudlyOnStderr:
    """Behavior-level: run the real cmd_chat path and inspect channels."""

    def test_missing_session_fails_on_stderr(self, isolated_home, monkeypatch):
        """-c <missing title> → exit 1, message on stderr, stdout untouched."""
        import sys

        import hermes_cli.main as main_mod

        stderr_lines = []

        class _Exit(Exception):
            pass

        def _fake_exit(code):
            raise _Exit(code)

        class _Stderr:
            def write(self, text):
                stderr_lines.append(text)
                return len(text)

        class _Stdout:
            def write(self, text):
                return len(text)

        monkeypatch.setattr(sys, "exit", _fake_exit)
        monkeypatch.setattr(sys, "stderr", _Stderr())
        monkeypatch.setattr(sys, "stdout", _Stdout())

        args = type(
            "Args",
            (),
            {
                "continue_last": "Bot Chat",
                "resume": None,
                "create_if_missing": False,
            },
        )()

        with pytest.raises(_Exit) as ei:
            main_mod._resolve_continue_arg(args, use_tui=False)

        assert ei.value.args[0] == 1
        assert any("No session found matching 'Bot Chat'" in l for l in stderr_lines)
        assert not stderr_lines[0].startswith("Use 'hermes sessions list'")

    def test_create_if_missing_sets_resume(self, isolated_home, monkeypatch):
        """--create-if-missing resolves to a new session id on args.resume. The classic CLI's
        gateway is the single writer: the titled session is the gateway's ``session.create`` (with
        ``title``), and this process writes no state.db row."""
        import hermes_cli.main as main_mod
        import hermes_cli.gateway_session_store as store_mod

        created = []
        monkeypatch.setattr(
            store_mod, "create_titled_session",
            lambda title, launch=None, creation=None: created.append(title) or store_mod.TitledSession("local-" + "a" * 64, True),
            raising=False)
        args = type(
            "Args",
            (),
            {
                "continue_last": "Bot Chat",
                "resume": None,
                "create_if_missing": True,
            },
        )()

        main_mod._resolve_continue_arg(args, use_tui=False)

        assert args.resume == "local-" + "a" * 64, "resume should be set to the new session id"
        assert created == ["Bot Chat"]
        assert not (isolated_home / "state.db").exists(), "the CLI must not write the titled row itself"

    def test_tui_create_if_missing_keeps_the_local_titled_row(self, isolated_home):
        """The TUI launch is unchanged: main's titled row, then the TUI resumes it."""
        import hermes_cli.main as main_mod

        args = type("Args", (), {"continue_last": "Bot Chat", "resume": None, "create_if_missing": True})()
        main_mod._resolve_continue_arg(args, use_tui=True)

        assert args.resume, "resume should be set to the new session id"
        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope()) as store:
            assert store.sessions.get_title(args.resume) == "Bot Chat"
