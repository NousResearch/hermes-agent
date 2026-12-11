"""A run of one built-in command builds only that command's parser group (``main._CLI_GROUPS``);
it must parse exactly as the full tree does, or startup is faster but wrong."""

from __future__ import annotations

import pytest

from hermes_cli import main
from hermes_cli._parser import build_top_level_parser, parse_cli_args, parse_one_group


def _names_registered(attach) -> set[str]:
    parser, subparsers, _ = build_top_level_parser()
    before = set(subparsers.choices)
    attach(subparsers, parser)
    return set(subparsers.choices) - before


def test_each_group_declares_the_top_level_names_it_registers():
    for names, attach in main._CLI_GROUPS:
        if names:
            assert _names_registered(attach) == set(names), names


def _outcome(parser, subparsers, argv):
    """The parse's result, comparable across two builds of the same tree."""
    import argparse

    try:
        namespace = vars(parse_cli_args(parser, subparsers, argv))
    except (SystemExit, argparse.ArgumentError) as exc:
        return type(exc).__name__, str(exc)
    return {k: v.format_help() if isinstance(v, argparse.ArgumentParser)
            else getattr(v, "__qualname__", v) if callable(v) else v for k, v in namespace.items()}


@pytest.mark.parametrize("command", sorted(main._LONE_GROUP_COMMANDS))
def test_a_lone_group_parses_and_helps_like_the_full_tree(command, capsys):
    full_parser, full_sub = main._build_cli_parser()
    lone_parser, lone_sub = main._build_cli_parser(command)

    assert lone_sub.choices[command].format_help() == full_sub.choices[command].format_help()
    full = _outcome(full_parser, full_sub, [command])
    full_output = capsys.readouterr()
    assert _outcome(lone_parser, lone_sub, [command]) == full
    assert capsys.readouterr() == full_output


def test_a_lone_parse_that_fails_says_nothing_and_defers_to_the_full_tree(capsys):
    parser, subparsers = main._build_cli_parser("config")

    assert parse_one_group(lambda: parse_cli_args(parser, subparsers, ["config", "--no-such-flag"])) is None
    assert capsys.readouterr() == ("", "")


def test_building_the_whole_tree_loads_no_handler_module(tmp_path):
    """Bare ``hermes``, ``hermes --help`` and any run with a leading flag build every group, so a
    builder that imports its handlers' module (and with it rich, the kanban kernel, the LSP manager,
    an HTTP client) costs every one of those starts. Handlers load when they run."""
    import os
    import subprocess
    import sys

    handler_side = (
        "agent.lsp.manager", "agent.skill_commands", "asyncio", "hermes_cli.fallback_cmd",
        "hermes_cli.kanban_db", "hermes_cli.moa_cmd", "hermes_cli.onepassword_secrets_cli",
        "hermes_cli.peer_cmd", "hermes_cli.projects_db", "hermes_cli.proxy_cli",
        "hermes_cli.release_channels", "hermes_cli.secrets_cli", "http.client", "persistence",
        "rich.console", "webbrowser",
    )
    code = ("import sys\nfrom hermes_cli import main\nmain._build_cli_parser(None)\n"
            f"print(sorted(m for m in {handler_side!r} if m in sys.modules))")
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                            check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("argv", [
    [], ["--tui"], ["--tui", "-r", "abc"], ["--tui", "-c"], ["--cli", "-c", "my session"], ["chat", "--tui", "-q", "hi"],
    ["-m", "x", "--provider", "y", "chat"], ["--yolo", "--tui"], ["--version"], ["-z", "do it"],
    ["chat", "--no-such-flag"], ["--no-such-flag"],
])
def test_a_chat_only_parse_matches_the_whole_tree(argv, monkeypatch, capsys):
    """A TUI launch (or chat flags the fast chat path does not take) parses against a tree holding
    only ``chat``; what stands must be what the whole tree gives, and anything else falls back."""
    from hermes_cli._parser import parse_chat_only

    monkeypatch.setattr("sys.argv", ["hermes", *argv])
    assert main._parses_as_chat_only(argv)
    full_parser, full_sub = main._build_cli_parser()
    full = _outcome(full_parser, full_sub, argv)
    full_output = capsys.readouterr()
    chat_parser, chat_sub = main._build_cli_parser("chat")
    assert set(chat_sub.choices) == {"chat"}

    args = parse_chat_only(lambda: parse_cli_args(chat_parser, chat_sub, argv))
    if args is None:
        assert isinstance(full, tuple) or full.get("command") not in (None, "chat")  # the whole tree decides
        assert capsys.readouterr() == ("", "")
    else:
        assert _outcome(chat_parser, chat_sub, argv) == full
        assert capsys.readouterr() == full_output


@pytest.mark.parametrize("argv", [["--help"], ["chat", "-h"], ["-c", "model"], ["--tui", "gateway", "run"], ["frobnicate"]])
def test_runs_that_need_the_whole_tree_never_parse_chat_only(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["hermes", *argv])
    assert not main._parses_as_chat_only(argv)


def test_a_run_exits_without_walking_the_heap_again(tmp_path):
    """main() collects what is garbage at exit, then freezes the rest, so interpreter finalization
    does not walk every object again (~20 ms a run)."""
    import os
    import subprocess
    import sys

    code = ("import atexit, gc, sys\n"
            "atexit.register(lambda: print('frozen', gc.get_freeze_count() > 0, file=sys.__stderr__))\n"
            "sys.argv = ['hermes', 'config', 'get', 'model.provider']\n"
            "from hermes_cli.main import main\nmain()\n")
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                            check=False)

    assert "frozen True" in result.stderr, result.stderr  # the key is unset here: exit code 1, same exit path
