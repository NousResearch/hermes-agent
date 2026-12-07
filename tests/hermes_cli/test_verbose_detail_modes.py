"""/verbose is the one "how much detail do I see" command in the classic CLI: bare cycles,
a level word sets the tool-progress mode, and ``/verbose focus [on|off|status]`` is ``/focus``."""

from unittest.mock import patch

import pytest


def _host(tool_progress="all"):
    from cli import HermesCLI

    host = HermesCLI.__new__(HermesCLI)
    host.tool_progress_mode = tool_progress
    host._focus_view_enabled = False
    host._focus_saved_tool_progress = None
    host._focus_hidden_lines = 0
    host._focus_last_counted_tool = None
    host.agent = None
    return host


def _run(host, command):
    """Dispatch *command* the way ``process_command`` does (handler name + whether it gets the text)."""
    from cli import HermesCLI

    name, pass_command = HermesCLI._slash_handler(command.split()[0][1:])
    getattr(host, name)(*([command] if pass_command else []))


def _focus_state(host):
    return (host._focus_view_enabled, host._focus_saved_tool_progress, host.tool_progress_mode)


@pytest.mark.parametrize("merged, legacy", [
    ("/verbose focus on", "/focus on"),
    ("/verbose focus", "/focus"),
    ("/verbose focus status", "/focus status"),
])
def test_verbose_focus_does_what_focus_does(merged, legacy):
    results = []
    for command in (merged, legacy):
        host = _host("verbose")
        with patch("cli.save_config_value", return_value=True) as saver, patch("cli._cprint") as printer:
            _run(host, command)
        results.append((_focus_state(host), saver.call_args_list, printer.call_args_list))
    assert results[0] == results[1]


def test_verbose_level_word_sets_the_mode_and_bare_still_cycles():
    host = _host("off")
    with patch("cli.save_config_value", return_value=True), patch("cli._cprint"):
        _run(host, "/verbose all")
        assert host.tool_progress_mode == "all"
        _run(host, "/verbose")
        assert host.tool_progress_mode == "verbose"
