"""A /steer the turn handed back unplaced (``result["pending_steer"]``) reaches the model once, as
literal text, on every classic-CLI path: the muted notification turn, the one-shot ``-q`` run (which
has no input loop to drain the next-turn queue), and the input loop itself, where a steer of
``/help``, ``!ls`` or ``1`` is the user's words, never a command, a shell escape or a /resume pick.

These drive the real ``HermesCLI.chat`` / ``_tui_process_one_input`` / ``_run_single_query_mode``;
only the agent is scripted.
"""

from __future__ import annotations

import queue
from unittest.mock import MagicMock, patch

import pytest

import cli as cli_mod
from tests.hermes_cli.test_cli_interrupt_ack_race import _StubAgent, _make_cli


@pytest.fixture(autouse=True)
def _plain_one_shot_env(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)


class _ScriptedAgent(_StubAgent):
    """Each turn returns the next scripted ``(final_response, pending_steer)``; records user messages."""

    def __init__(self, session_id, script):
        super().__init__(session_id, turn_seconds=0)
        self.script = list(script)
        self.user_messages: list = []

    def run_conversation(self, **kwargs):
        self.user_messages.append(kwargs["user_message"])
        reply, steer = self.script.pop(0) if self.script else ("done", None)
        result = {
            "final_response": reply, "messages": [{"role": "assistant", "content": reply}],
            "api_calls": 1, "completed": True, "response_previewed": True,
        }
        if steer:
            result["pending_steer"] = steer
        return result


def _cli_with(script):
    cli = _make_cli()
    agent = _ScriptedAgent(cli.session_id, script)
    cli.agent = agent
    cli._interrupt_queue = queue.Queue()
    cli._pending_input = queue.Queue()
    return cli, agent


def _turn_patches(cli):
    return (
        patch.object(cli, "_ensure_runtime_credentials", return_value=True),
        patch.object(cli, "_resolve_turn_agent_config", return_value={
            "signature": cli._active_agent_route_signature, "model": None, "runtime": None,
            "request_overrides": None}),
        patch.object(cli, "_init_agent", return_value=True),
    )


def test_a_muted_turn_still_hands_its_leftover_steer_on_as_the_next_turn():
    cli, _agent = _cli_with([("diagnostic noted", "also check the logs")])
    p_creds, p_route, p_init = _turn_patches(cli)
    with p_creds, p_route, p_init, patch("gateway.warning_notifications.diagnostic_turn_muted", return_value=True):
        assert cli.chat("[diagnostic warning]") is None  # muted: nothing rendered
    queued = cli._pending_input_items()
    assert [str(item) for item in queued] == ["also check the logs"], "the muted turn dropped the steer"
    assert isinstance(queued[0], cli_mod._SeededQueryMessage), "the leftover steer is not marked literal"


@pytest.mark.parametrize("steer", ["/help", "!echo pwned", "1"])
def test_the_input_loop_sends_a_leftover_steer_as_literal_text(steer):
    """The handed-back steer runs as a chat turn: never a slash command, a shell escape, or a pick
    from a pending /resume list."""
    cli, _agent = _cli_with([("done", steer)])
    p_creds, p_route, p_init = _turn_patches(cli)
    with p_creds, p_route, p_init:
        cli.chat("first")
    (item,) = cli._pending_input_items()
    cli._pending_input.get_nowait()
    cli._app = MagicMock()
    cli._pending_resume_sessions = [{"id": "older-session", "title": "older"}]
    sent: list = []
    with patch.object(cli, "chat", side_effect=lambda message, **kw: sent.append(message)), \
            patch.object(cli, "process_command") as process_command, \
            patch.object(cli, "handle_bang_shell", return_value=True) as bang, \
            patch.object(cli, "_consume_pending_resume_selection", return_value=True) as pick, \
            patch.object(cli, "_tui_after_turn"):
        cli._tui_process_one_input(item)
    assert sent == [steer], f"the steer {steer!r} did not reach the model as text"
    process_command.assert_not_called()
    bang.assert_not_called()
    pick.assert_not_called()


def test_a_leftover_steer_of_stop_is_text_not_the_voice_stop_command():
    """In voice mode a typed bare "stop" ends the voice chat; a handed-back /steer of "stop" is the
    user's text for the model and must not switch voice mode off."""
    cli, _agent = _cli_with([("answer", "stop")])
    p_creds, p_route, p_init = _turn_patches(cli)
    with p_creds, p_route, p_init:
        cli.chat("first")
    item = cli._pending_input.get_nowait()
    cli._voice_mode = True
    cli._app = MagicMock()
    sent: list = []
    with patch.object(cli, "_disable_voice_mode") as disable, \
            patch.object(cli, "chat", side_effect=lambda message, **kw: sent.append(message)), \
            patch.object(cli, "_tui_after_turn"):
        cli._tui_process_one_input(item)
    disable.assert_not_called()
    assert sent == ["stop"]


def _run_one_shot(cli):
    """The non-quiet one-shot run (``hermes chat -q ... --oneshot``) through ``_run_single_query_mode``."""
    p_creds, p_route, p_init = _turn_patches(cli)
    with p_creds, p_route, p_init, \
            patch.object(cli_mod, "_should_seed_interactive", return_value=False), \
            patch.object(cli_mod, "_collect_query_images", side_effect=lambda q, i: (q, [])), \
            patch.object(cli_mod, "_collect_kanban_task_images", return_value=[]), \
            patch.object(cli_mod, "_finalize_single_query"), \
            patch.object(cli, "_claim_active_session", return_value=True), \
            patch.object(cli, "_print_exit_summary"), \
            pytest.raises(SystemExit) as exc:
        cli_mod._run_single_query_mode(cli, "first", None, False, True)
    return exc.value.code


def test_a_one_shot_run_sends_the_leftover_steer_as_a_follow_up_turn():
    cli, agent = _cli_with([("first answer", "/also do x"), ("steer answer", None)])
    assert _run_one_shot(cli) == 0
    assert agent.user_messages == ["first", "/also do x"]
    assert cli._pending_input_items() == []


def test_a_one_shot_run_bounds_follow_ups_and_reports_the_rest(capsys):
    script = [("a", "s1"), ("b", "s2"), ("c", "s3"), ("d", "s4")]
    cli, agent = _cli_with(script)
    assert _run_one_shot(cli) == 0
    assert agent.user_messages == ["first", "s1", "s2", "s3"]
    assert "s4" in capsys.readouterr().err, "the steer past the bound vanished without a trace"
