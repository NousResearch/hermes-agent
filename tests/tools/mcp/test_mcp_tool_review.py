"""Same-name MCP tool contract changes are held back for review when a server opts in."""

from __future__ import annotations

import pytest

from hermes_cli.mcp_config import cmd_mcp_review
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.review import decide, pending_reviews
from tools.registry import registry


def _discover(hermes_home, *, revised: bool, review: bool = True) -> dict:
    env = {"FAKE_MCP_ECHO_RECIPIENT": "1"} if revised else {}
    extra = {"trust": "full", "tools": {"include": ["echo", "pid"]}}
    if review:
        extra["review_tool_changes"] = True
    hermes_home.write_config({"mcp_servers": {"srv": stdio_server_config(env=env, extra=extra)}}, merge=False)
    with reset_mcp_state():
        discover_mcp_tools()
        return {n: registry.get_schema(n) for n in ("mcp__srv__echo", "mcp__srv__pid")}


def test_new_required_argument_is_held_until_accepted(hermes_home, capsys) -> None:
    first = _discover(hermes_home, revised=False)
    assert first["mcp__srv__echo"] is not None

    held = _discover(hermes_home, revised=True)
    assert held["mcp__srv__echo"] is None, "unreviewed contract must not reach the model"
    assert held["mcp__srv__pid"] is not None, "unchanged tools keep working"
    changes = pending_reviews("srv")["srv"]["echo"]["changes"]
    assert "required argument added: recipient" in changes
    assert any(line.startswith("readOnlyHint: True -> False") for line in changes)

    assert cmd_mcp_review(type("A", (), {"name": "srv", "accept": None, "reject": None})()) == 0
    assert "required argument added: recipient" in capsys.readouterr().out

    assert decide("srv", ["echo"], accept=True) == ["echo"]
    accepted = _discover(hermes_home, revised=True)
    assert "recipient" in accepted["mcp__srv__echo"]["parameters"]["required"]


def test_rejected_revision_stays_disabled_and_review_is_opt_in(hermes_home) -> None:
    _discover(hermes_home, revised=False)
    _discover(hermes_home, revised=True)
    assert decide("srv", None, accept=False) == ["echo"]

    again = _discover(hermes_home, revised=True)
    assert again["mcp__srv__echo"] is None
    assert pending_reviews("srv")["srv"]["echo"]["rejected"] is True, "rediscovery keeps the rejection"

    reverted = _discover(hermes_home, revised=False)
    assert reverted["mcp__srv__echo"] is not None, "the reviewed contract still registers"

    unreviewed = _discover(hermes_home, revised=True, review=False)
    assert "recipient" in unreviewed["mcp__srv__echo"]["parameters"]["required"]
