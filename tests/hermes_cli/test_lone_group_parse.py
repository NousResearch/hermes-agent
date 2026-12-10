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
