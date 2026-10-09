"""Exact-empty MCP --args placeholders must not be saved. Issue #26886."""

import argparse

from hermes_cli.mcp_config import _resolve_add_target


def _args(values):
    return argparse.Namespace(url=None, mcp_command="npx", args=values, target=[])


def test_exact_empty_arg_is_dropped():
    _url, command, cmd_args = _resolve_add_target(_args([""]))
    assert command == "npx"
    assert cmd_args == []


def test_whitespace_only_arg_is_kept():
    _url, _command, cmd_args = _resolve_add_target(_args([" "]))
    assert cmd_args == [" "]
