import os
from unittest.mock import MagicMock, patch

import pytest

from cli import HermesCLI


def _make_cli():
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.session_id = "current_session"
    cli_obj._resumed = False
    cli_obj._pending_title = None
    cli_obj.conversation_history = []
    cli_obj.agent = None
    cli_obj._session_db = MagicMock()
    cli_obj._pending_resume_sessions = None
    # _handle_resume_command now triggers _display_resumed_history (#31695),
    # which reads self.resume_display. "minimal" short-circuits the recap so
    # the test only exercises session-switch behavior.
    cli_obj.resume_display = "minimal"
    return cli_obj


class TestCliResumeCommand:
    def test_show_recent_sessions_includes_indexes_and_resume_hint(self, capsys):
        cli_obj = _make_cli()
        cli_obj._list_recent_sessions = MagicMock(return_value=[
            {"id": "sess_002", "title": "Coding", "preview": "build feature", "last_active": None},
            {"id": "sess_001", "title": "Research", "preview": "read docs", "last_active": None},
        ])

        shown = cli_obj._show_recent_sessions(reason="resume")
        output = capsys.readouterr().out

        assert shown is True
        assert "Coding" in output
        assert "Research" in output



    def test_handle_resume_by_index_switches_to_numbered_session(self):
        cli_obj = _make_cli()
        cli_obj._list_recent_sessions = MagicMock(return_value=[
            {"id": "sess_002", "title": "Coding"},
            {"id": "sess_001", "title": "Research"},
        ])
        cli_obj._session_db.get_session.return_value = {"id": "sess_001", "title": "Research"}
        cli_obj._session_db.get_resume_conversations.return_value = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ], [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        # resolve_resume_session_id passes the id through when no compression chain.
        cli_obj._session_db.resolve_resume_session_id.return_value = "sess_001"

        with (
            patch("hermes_cli.main._resolve_session_by_name_or_id", return_value=None),
            patch("cli._cprint") as mock_cprint,
        ):
            cli_obj._handle_resume_command("/resume 2")

        printed = " ".join(str(call) for call in mock_cprint.call_args_list)
        assert cli_obj.session_id == "sess_001"
        assert "Research" in printed

    def test_handle_resume_by_index_out_of_range(self):
        cli_obj = _make_cli()
        cli_obj._list_recent_sessions = MagicMock(return_value=[
            {"id": "sess_002", "title": "Coding"},
        ])

        with patch("cli._cprint") as mock_cprint:
            cli_obj._handle_resume_command("/resume 9")

        assert mock_cprint.called
        assert cli_obj.session_id == "current_session"




class TestCliResumeRestoresCwd:
    """Mid-chat /resume must retarget the working directory to where the
    session was started — the same contract as a startup ``hermes -c`` /
    ``--resume``.

    Regression coverage for #38562: ``_restore_session_cwd()`` was wired into
    the startup resume paths but not into ``_handle_resume_command()``, so an
    interactive ``/resume`` (and ``/sessions <id>``, which delegates here) left
    the process + ``TERMINAL_CWD`` pointing at whatever directory the user had
    cd'd into — so the terminal/code-exec tools and relative paths ran in the
    wrong repo.
    """

    def _resumable_cli(self, session_meta):
        cli_obj = _make_cli()
        cli_obj._session_db.get_session.return_value = session_meta
        cli_obj._session_db.get_resume_conversations.return_value = [
            {"role": "user", "content": "hello"},
        ], [
            {"role": "user", "content": "hello"},
        ]
        cli_obj._session_db.resolve_resume_session_id.return_value = session_meta["id"]
        return cli_obj

    def test_handle_resume_restores_recorded_cwd(self, tmp_path):
        recorded = str(tmp_path)
        cli_obj = self._resumable_cli({"id": "sess_dir", "title": "Dir", "cwd": recorded})

        with (
            patch("hermes_cli.main._resolve_session_by_name_or_id", return_value="sess_dir"),
            patch("cli._cprint"),
            patch.object(cli_obj, "_console_print"),
            patch("os.chdir") as mock_chdir,
            patch.dict(os.environ, {}, clear=False),
        ):
            cli_obj._handle_resume_command("/resume Dir")
            # Assert inside the patch.dict scope — it restores os.environ on exit.
            assert os.environ.get("TERMINAL_CWD") == recorded

        mock_chdir.assert_called_once_with(recorded)


class TestPendingResumeNumberedSelection:
    """Bare `/resume` arms a one-shot prompt so the next bare number resumes.

    Regression coverage for #34584: previously, running `/resume` (no args)
    printed the recent-sessions list but left no selection state armed, so
    typing just `3` on the next line was sent to the agent as chat instead of
    resuming session #3.
    """

    def test_bare_resume_arms_pending_selection(self):
        cli_obj = _make_cli()
        sessions = [
            {"id": "sess_002", "title": "Coding"},
            {"id": "sess_001", "title": "Research"},
        ]
        cli_obj._list_recent_sessions = MagicMock(return_value=sessions)
        cli_obj._show_recent_sessions = MagicMock(return_value=True)

        with patch("cli._cprint"):
            cli_obj._handle_resume_command("/resume")

        assert cli_obj._pending_resume_sessions == sessions


    def test_pending_number_resumes_selected_session(self):
        cli_obj = _make_cli()
        sessions = [
            {"id": "sess_002", "title": "Coding"},
            {"id": "sess_001", "title": "Research"},
        ]
        cli_obj._pending_resume_sessions = sessions
        # _handle_resume_command("/resume 2") re-resolves the index via
        # _list_recent_sessions, so it must return the same list.
        cli_obj._list_recent_sessions = MagicMock(return_value=sessions)
        cli_obj._session_db.get_session.return_value = {"id": "sess_001", "title": "Research"}
        cli_obj._session_db.get_resume_conversations.return_value = [
            {"role": "user", "content": "hello"},
        ], [
            {"role": "user", "content": "hello"},
        ]
        cli_obj._session_db.resolve_resume_session_id.return_value = "sess_001"

        with (
            patch("hermes_cli.main._resolve_session_by_name_or_id", return_value=None),
            patch("cli._cprint"),
        ):
            consumed = cli_obj._consume_pending_resume_selection("2")

        assert consumed is True
        assert cli_obj.session_id == "sess_001"
        # One-shot: prompt is disarmed after consuming.
        assert cli_obj._pending_resume_sessions is None




    def test_pending_disarmed_by_other_command(self):
        cli_obj = _make_cli()
        cli_obj._pending_resume_sessions = [{"id": "sess_002", "title": "Coding"}]
        # Stub out the help handler so process_command("/help") is cheap.
        cli_obj.show_help = MagicMock()

        cli_obj.process_command("/help")

        # A non-resume command disarms the one-shot prompt (#34584).
        assert cli_obj._pending_resume_sessions is None




class TestResumeFlushesBeforeEndSession:
    """Regression for #47202: /resume must flush un-persisted messages to
    the session DB before ending the old session, just like /new and
    compress_context() already do."""

    def test_resume_flushes_when_agent_present(self):
        cli_obj = _make_cli()
        cli_obj.conversation_history = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        agent = MagicMock()
        cli_obj.agent = agent

        cli_obj._session_db.get_session.return_value = {"id": "target", "title": "T"}
        cli_obj._session_db.get_resume_conversations.return_value = ([], [])
        cli_obj._session_db.resolve_resume_session_id.return_value = "target"

        with (
            patch("hermes_cli.main._resolve_session_by_name_or_id", return_value="target"),
            patch("cli._cprint"),
        ):
            cli_obj._handle_resume_command("/resume target")

        agent._flush_messages_to_session_db.assert_called_once_with(
            [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}],
            conversation_history=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}],
        )
        cli_obj._session_db.end_session.assert_called_once()


class TestResumeOpensTheTargetOnTheGateway:
    """/resume on the gateway session store: one ``session.resume`` of the target classifies it before
    anything changes. A real store, so the switch takes its gateway path (a ``MagicMock`` store is not
    a ``GatewaySessionStore`` and skips it); the gateway double admits or refuses ``session.resume``."""

    def _switch(self, refusal=None, *, target_info=None, stored=None):
        from hermes_cli.gateway_agent import GatewayAgent
        from hermes_cli.gateway_client import GatewayRPCError
        from hermes_cli.gateway_connection import GatewayConnection
        from hermes_cli.gateway_session_store import GatewaySessionStore

        calls = []

        def gateway(method, **params):
            calls.append((method, params))
            if method == "session.resume" and params["session_id"] == "target" and refusal:
                raise GatewayRPCError(refusal)
            if method == "session.resume":
                sid = params["session_id"]
                info = target_info if sid == "target" and target_info else {}
                return {"stored_session_id": sid, "subscription_id": f"sub-{sid}", "info": info,
                        "revision": 3, "execution_generation": 3}
            return {}

        conn = GatewayConnection()
        conn.start = lambda *_a, **_k: None
        conn.call = gateway
        store = GatewaySessionStore(conn)
        store._reader = MagicMock()
        store._reader.get_session.return_value = {"id": "target", "title": "T", **(stored or {})}
        store._reader.resolve_resume_session_id.return_value = "target"
        store._reader.get_resume_conversations.return_value = ([], [])
        store.attach("current_session")
        calls.clear()
        cli_obj = _make_cli()
        cli_obj._session_db = store
        if stored:
            cli_obj.model, cli_obj.provider = "ambient", "custom:ambient"
            cli_obj.base_url, cli_obj.api_key, cli_obj.api_mode = "https://ambient.example/v1", "", "chat_completions"
            cli_obj.agent = GatewayAgent(session_db=store, session_id=cli_obj.session_id,
                                         model=cli_obj.model, provider=cli_obj.provider)
            cli_obj._console_print = lambda text: None
        with (
            patch("hermes_cli.main._resolve_session_by_name_or_id", return_value="target"),
            patch("cli._cprint") as mock_cprint,
        ):
            cli_obj._handle_resume_command("/resume target")
        printed = " ".join(str(call) for call in mock_cprint.call_args_list)
        return cli_obj, conn, calls, printed

    @pytest.mark.parametrize("previous_model", ["shared", "previous"])
    def test_resume_does_not_commit_the_last_turn_over_the_owner_pick(self, previous_model, monkeypatch):
        # The owner committed a pick since the last turn. Its nested route is still in SQLite.
        info = {"model": "shared", "provider": "custom:chosen"}
        previous = {"model": previous_model, "provider": "custom:previous", "base_url": "https://previous.example/v1"}
        stored = {"model": "shared", "model_config": {"provider": "custom:chosen", "gateway_runtime": previous}}
        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {
            "base_url": f"https://{kw['requested'].removeprefix('custom:')}.example/v1", "api_key": "test-only"})

        cli, _, calls, _ = self._switch(target_info=info, stored=stored)

        assert not [p for method, p in calls if method == "session.mutate"]
        assert (cli.model, cli.provider, cli.requested_provider) == ("shared", "custom:chosen", "custom:chosen")
        assert cli.agent is not None
        assert (cli.agent.model, cli.agent.provider) == ("shared", "custom:chosen")
        assert cli.base_url == "https://chosen.example/v1"

    @pytest.mark.parametrize("row_model", ["MiniMax-M2.5", None], ids=["ambient-route", "no-row-model"])
    def test_resume_uses_the_attached_pick_when_the_row_alone_would_be_a_noop(self, row_model, monkeypatch):
        info = {"model": "MiniMax-M2.5", "provider": "opencode-go"}
        stored = {"model": row_model}
        if row_model:
            previous = {"model": "ambient", "provider": "custom:ambient", "api_mode": "chat_completions"}
            stored["model_config"] = {"provider": info["provider"], "gateway_runtime": previous}
        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {
            "base_url": "https://opencode.ai/zen/go", "api_key": "test-only"})

        cli, _, calls, _ = self._switch(target_info=info, stored=stored)

        assert (cli.model, cli.provider, cli.api_mode) == ("MiniMax-M2.5", "opencode-go", "anthropic_messages")
        assert cli.base_url == "https://opencode.ai/zen/go"
        assert cli.agent is not None
        assert (cli.agent.model, cli.agent.provider) == (cli.model, cli.provider)
        assert not [p for method, p in calls if method == "session.mutate"]

    def test_partial_attach_never_turns_a_row_read_into_a_model_pick(self):
        # A history mount can lack a live route. Keep the local row fallback read-only.
        stored = {"model": "saved", "model_config": {"provider": "custom:ambient"}}
        cli, _, calls, _ = self._switch(target_info={}, stored=stored)

        assert not [p for method, p in calls if method == "session.mutate"]
        assert cli.agent is not None
        assert cli.model == cli.agent.model == "saved"

    def test_an_openable_target_is_subscribed_and_the_old_session_detached(self):
        cli_obj, conn, calls, _ = self._switch()

        assert cli_obj.session_id == "target"
        assert conn.states["target"].subscription_id == "sub-target"
        assert [method for method, _ in calls] == ["session.resume", "session.detach"]
        assert conn.states["current_session"].subscription_id is None

    @pytest.mark.parametrize("refusal", ["not_found", "permission_denied", "profile_mismatch"])
    def test_a_refused_target_keeps_the_current_session(self, refusal):
        from agent.i18n import t

        cli_obj, conn, calls, printed = self._switch(refusal)

        assert cli_obj.session_id == "current_session"
        assert conn.states["current_session"].subscription_id == "sub-current_session"
        assert calls == [("session.resume", {"session_id": "target"})]  # asked once, nothing detached
        assert t("gateway.resume.switch_failed") in printed and refusal in printed
