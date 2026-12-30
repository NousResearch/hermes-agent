"""Regression tests for collapsed paste references passed to /queue."""

from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from prompt_toolkit.buffer import Buffer

from cli import HermesCLI


def test_queue_expands_collapsed_paste_reference(tmp_path):
    pasted = "first\nmiddle\nlast"
    paste_file = tmp_path / "paste.txt"
    paste_file.write_text(pasted, encoding="utf-8")
    placeholder = f"[Pasted text #1: 3 lines → {paste_file}]"
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj._agent_running = False
    cli_obj._pending_input = Queue()
    cli_obj._pending_resume_sessions = None

    with patch("cli._cprint"):
        assert cli_obj.process_command(f"/queue {placeholder}") is True

    assert cli_obj._pending_input.get_nowait() == pasted


@pytest.mark.parametrize("folded", [True, False], ids=["paste-then-command", "command-then-paste"])
@pytest.mark.parametrize("command", ["/queue {}", "/queue add {}", "/queue edit 1 {}", "/steer {}"])
@pytest.mark.parametrize("first_line", ["!touch pwned", "/new now"])
def test_a_queued_paste_is_a_message_never_a_command(tmp_path, command, first_line, folded):
    """The user typed ``/queue`` and pasted a document: its first characters pick neither the shell nor a command."""
    pasted = f"{first_line}\nmiddle\nlast"
    (tmp_path / "paste.txt").write_text(pasted, encoding="utf-8")
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj._agent_running = False
    cli_obj._pending_input = Queue()
    cli_obj._app = SimpleNamespace(invalidate=lambda: None)
    cli_obj._typed_voice_stop = lambda _text: False
    for name in ("chat", "handle_bang_shell", "_tui_run_slash_input", "_tui_after_turn", "_turn_summary_begin"):
        setattr(cli_obj, name, Mock(return_value=None))

    with patch("cli._cprint"):
        if "edit" in command:
            cli_obj.process_command("/queue placeholder")
        text = command.format(f"[Pasted text #1: 3 lines → {tmp_path / 'paste.txt'}]")
        if not folded:  # the composer already starts with "/", so the paste goes in as plain text
            buf = Buffer()
            buf.insert_text(command.format(""))
            cli_obj.config = {}
            cli_obj._tui_handle_paste(SimpleNamespace(data=pasted, current_buffer=buf, app=cli_obj._app))
            text = buf.text
            assert text == command.format(pasted)
        cli_obj.process_command(text)
        cli_obj._tui_process_one_input(cli_obj._pending_input.get_nowait())
        assert cli_obj.chat.call_args.args[0] == pasted
        cli_obj.handle_bang_shell.assert_not_called()
        cli_obj._tui_run_slash_input.assert_not_called()

        cli_obj.handle_bang_shell.return_value = True  # a typed "!" keeps running as shell, as before
        cli_obj.process_command("/queue !ls")
        cli_obj._tui_process_one_input(cli_obj._pending_input.get_nowait())
    cli_obj.handle_bang_shell.assert_called_once_with("!ls")
    assert cli_obj.chat.call_count == 1
