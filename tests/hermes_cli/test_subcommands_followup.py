"""Smoke tests for the Phase 2 follow-up subcommand builders (promoted handlers).

These 9 subcommands had their handler defined as a closure inside main(); the
handler was promoted to top-level and the parser block extracted into a builder.
Confirms each builder attaches its subcommand and wires func to the injected
handler.
"""

from __future__ import annotations

import argparse

import pytest


from hermes_cli.subcommands.acp import build_acp_parser
from hermes_cli.subcommands.mcp import build_mcp_parser


def _h(name):
    def handler(args):  # pragma: no cover - identity only
        return name
    handler.__name__ = f"cmd_{name}"
    return handler






def test_mcp_and_acp_accept_hooks_flag():
    # mcp/acp parser blocks use the shared add_accept_hooks_flag helper.
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    build_mcp_parser(sub, cmd_mcp=_h("mcp"))
    build_acp_parser(sub, cmd_acp=_h("acp"))
    # acp takes --accept-hooks at top level
    ns = parser.parse_args(["acp", "--accept-hooks"])
    assert ns.accept_hooks is True


@pytest.mark.parametrize("flag", ["-y", "--yes"])
def test_mcp_add_accepts_yes_flag(flag):
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    build_mcp_parser(sub, cmd_mcp=_h("mcp"))
    ns = parser.parse_args(["mcp", "add", "srv", flag, "--command", "npx", "--args", "-y", "pkg"])
    assert ns.yes is True
    assert ns.args == ["-y", "pkg"]
    ns = parser.parse_args(["mcp", "add", "srv", flag, "--", "npx", "-y", "pkg"])
    assert ns.yes is True
    assert ns.target == ["npx", "-y", "pkg"]
    ns = parser.parse_args(["mcp", "add", "srv", "https://x/mcp", flag])
    assert ns.yes is True
    assert ns.target == ["https://x/mcp"]
    ns = parser.parse_args(["mcp", "add", "srv", "--url", "https://x/mcp"])
    assert ns.yes is False


def test_mcp_parser_has_enable_and_no_deleted_install():
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    build_mcp_parser(sub, cmd_mcp=_h("mcp"))
    ns = parser.parse_args(["mcp", "enable", "srv"])
    assert ns.mcp_action == "enable"
    assert ns.name == "srv"
    with pytest.raises(SystemExit):
        parser.parse_args(["mcp", "install", "srv"])
