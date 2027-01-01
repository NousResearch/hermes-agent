"""A message sent while the agent runs is echoed in full, not cut to an 80-character preview.

The busy acks (redirect, steer mode, /steer) used to print ``text[:80] + "..."``, so any
message longer than one line lost everything after its first ~80 characters in the only
place it was shown. The message now goes through the submitted-prompt echo, so the whole
draft shows and ``display.user_message_preview`` decides how much of a long one is kept.
"""
from __future__ import annotations

import queue
from unittest.mock import patch

import pytest

import cli as cli_mod
from agent.onboarding import BUSY_INPUT_FLAG

FIRST_LINE = (
    "first line of the mid-run note that is long enough to pass the old eighty character cut"
)
MESSAGE = "\n".join([FIRST_LINE, "second line of the note", "third line of the note"])


class _Agent:
    _supports_active_turn_redirect = True

    def steer(self, text):
        return True

    def redirect(self, text):
        return True


def _shell(mode: str, preview_lines: tuple[int, int] = (999, 0)):
    shell = object.__new__(cli_mod.HermesCLI)
    shell.busy_input_mode = mode
    shell.agent = _Agent()
    shell._agent_running = True
    shell._pending_input = queue.Queue()
    shell._interrupt_queue = queue.Queue()
    shell._gateway_queue_store = lambda: None
    shell._modern_layout = True
    shell._attached_images = []
    shell.user_message_preview_first_lines, shell.user_message_preview_last_lines = preview_lines
    return shell


def _run(shell, call) -> str:
    """Run ``call`` with ``_cprint`` captured; return everything it printed."""
    lines: list[str] = []
    config = {"onboarding": {"seen": {BUSY_INPUT_FLAG: True}}}
    with patch.object(cli_mod, "_cprint", lines.append), \
            patch.dict(cli_mod.__dict__, {"CLI_CONFIG": config}):
        call()
    return "\n".join(lines)


@pytest.mark.parametrize("mode, send, note", [
    ("interrupt", lambda shell: shell._tui_enter_while_busy(MESSAGE, [], MESSAGE), "Redirected current run"),
    ("steer", lambda shell: shell._tui_enter_while_busy(MESSAGE, [], MESSAGE), "Steered into current run"),
    ("steer", lambda shell: shell._cmd_steer("/steer " + MESSAGE), "Steered into current run"),
])
def test_a_message_taken_mid_run_is_echoed_whole(mode, send, note):
    shell = _shell(mode)

    out = _run(shell, lambda: send(shell))

    assert note in out
    assert [line for line in MESSAGE.splitlines() if line not in out] == []


def test_the_busy_echo_follows_the_user_message_preview_setting():
    message = "\n".join(f"line {i}" for i in range(1, 7))
    shell = _shell("interrupt", preview_lines=(2, 0))

    out = _run(shell, lambda: shell._tui_enter_while_busy(message, [], message))

    assert "line 1" in out and "line 2" in out
    assert "line 3" not in out
    assert "more lines" in out
