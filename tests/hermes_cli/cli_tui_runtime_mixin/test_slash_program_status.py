"""A slash command after a finished turn: the stale error/done outcome gives way to idle."""
from unittest.mock import MagicMock

import pytest

from cli import HermesCLI


def _cli(outcome):
    cli = HermesCLI.__new__(HermesCLI)
    for attr in ("_approval_state", "_slash_confirm_state", "_sudo_state", "_secret_state",
                 "_connection_state", "_clarify_state"):
        setattr(cli, attr, None)
    cli._agent_running = False
    cli._program_status_closed = False
    cli._program_turn_outcome = outcome
    cli._program_status_last = (outcome[0], "", outcome[1])  # what the tab shows now
    cli._pending_agent_seed = None
    cli._should_exit = False
    cli._app = MagicMock()
    cli._sync_program_resume = MagicMock()
    cli.process_command = MagicMock(return_value=True)
    cli.reports = []
    cli._report_program_status = lambda state, kind="", message="": cli.reports.append(state)
    return cli


@pytest.mark.parametrize("outcome", [("error", "HTTP 401: invalid api key"), ("done", "")])
def test_slash_command_clears_finished_outcome(outcome):
    cli = _cli(outcome)
    assert cli._tui_run_slash_input("/help") is None
    assert cli.reports == ["idle"]
    assert cli._program_turn_outcome is None


def test_quit_does_not_report():
    cli = _cli(("error", "boom"))
    cli.process_command = MagicMock(return_value=False)  # /quit
    cli._app.is_running = False
    cli._tui_run_slash_input("/quit")
    assert cli.reports == []
