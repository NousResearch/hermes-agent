"""``hermes connectors call``: only a labelled read runs, and a script can tell why nothing ran.

The MCP cases drive the real command against a real stdio server. No hosted answer is faked: the hosted
cases stop before any request, and the Portal label gate is checked on the listing's own row type.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from hermes_cli.config import save_config
from hermes_cli.connectors_cmd import EXIT_SIGN_IN
from hermes_cli.subcommands.connectors import build_connectors_parser
from tests.tools.mcp.fixtures.fake_mcp_server import stdio_server_config
from tests.tools.mcp.fixtures.runtime import reset_mcp_state
from tools.connectors import read
from tools.connectors.portal.wire import ConnectorTool

REPO = str(Path(__file__).resolve().parents[2])


def _run(capsys, *argv: str) -> tuple[int, dict]:
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["connectors", "call", *argv])
    rc = args.func(args)
    return rc, json.loads(capsys.readouterr().out)


@pytest.fixture
def server(tmp_path):
    """Configure the fixture server as ``docs``; returns the ledger its write tool appends to."""
    ledger = tmp_path / "ledger.json"

    def configure(**extra) -> Path:
        env = {"FAKE_MCP_LEDGER_PATH": str(ledger), "PYTHONPATH": REPO}
        save_config({"mcp_servers": {"docs": stdio_server_config(env=env, extra=extra)}})
        return ledger

    with reset_mcp_state():
        yield configure


def _row(slug: str, facet: str) -> ConnectorTool:
    return ConnectorTool(slug=slug, name=slug, description="", facet=facet, hints=[], categories=[],
                         no_auth=False, deprecated=False)


@pytest.mark.parametrize("name", ["GMAIL_FETCH_EMAILS", "FETCH_EMAILS"])
def test_a_portal_read_resolves_to_its_listed_slug(name):
    assert read.read_tool_slug([_row("GMAIL_FETCH_EMAILS", "read")], "gmail", name) == "GMAIL_FETCH_EMAILS"


@pytest.mark.parametrize("facets, code", [
    (["write"], "NOT_READ_ONLY"), (["destructive"], "NOT_READ_ONLY"), (["unclassified"], "NOT_READ_ONLY"),
    (["a-facet-from-a-newer-portal"], "NOT_READ_ONLY"), (["read", "write"], "NOT_READ_ONLY"), ([], "TOOL_NOT_FOUND"),
])
def test_anything_portal_does_not_call_a_read_is_refused(facets, code):
    # The name reads like a fetch on purpose: only the label counts.
    with pytest.raises(read.ConnectorReadError) as refused:
        read.read_tool_slug([_row("GMAIL_GET_X", facet) for facet in facets], "gmail", "GMAIL_GET_X")
    assert refused.value.code == code


def test_signed_out_has_its_own_exit_code(capsys):
    rc, out = _run(capsys, "gmail", "GMAIL_FETCH_EMAILS")

    assert rc == EXIT_SIGN_IN
    assert "hermes auth upgrade" in out["error"]["message"]


def test_an_app_turned_off_for_this_agent_stays_off(capsys):
    save_config({"tools": {"connectors": {"disabled_connectors": ["gmail"]}}})

    rc, out = _run(capsys, "gmail", "GMAIL_FETCH_EMAILS")

    assert (rc, out["error"]["code"]) == (1, "CONNECTOR_OFF_FOR_AGENT")


@pytest.mark.parametrize("bad", ["{", "[1]"])
def test_bad_arguments_are_a_usage_error(capsys, bad):
    with pytest.raises(SystemExit) as stopped:
        _run(capsys, "gmail", "GMAIL_FETCH_EMAILS", "--args", bad)
    assert stopped.value.code == 2


def test_a_profile_running_elsewhere_returns_json(capsys):
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_dir
    from hermes_constants import get_hermes_home

    folder = run_elsewhere_dir(get_hermes_home())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "default.json").write_text("{}", encoding="utf-8")
    rc, out = _run(capsys, "mcp:docs", "read_note")
    assert rc == 1 and out["error"]["code"] == "PROFILE_RUNS_ELSEWHERE"


def test_an_mcp_read_prints_its_whole_result(server, capsys):
    server(tool_costs={"structured": 0, "mutate": 1})

    rc, out = _run(capsys, "mcp:docs", "structured", "--args", '{"key": "é", "count": 2}')

    assert rc == 0
    assert (out["connector"], out["tool"]) == ("mcp:docs", "structured")
    assert out["data"]["structuredContent"] == {"key": "é", "count": 2, "status": "ok"}
    assert out["data"]["content"][0]["text"] == "summary for é"


@pytest.mark.parametrize("extra, tool, args, code", [
    ({}, "mutate", {"value": "x"}, "NOT_READ_ONLY"),
    ({"trust": "untrusted"}, "echo", {"text": "x"}, "NOT_READ_ONLY"),
    ({"tools": {"exclude": ["echo"]}}, "echo", {"text": "x"}, "TOOL_NOT_FOUND"),
    ({"tool_costs": {"echo": 1}}, "echo", {"text": "x"}, "PAID_TOOL"),
    ({"enabled": False}, "echo", {"text": "x"}, "SERVER_NOT_FOUND"),
    ({}, "app_error", {"reason": "nope"}, "TOOL_ERROR"),
])
def test_an_mcp_call_that_is_not_a_plain_read_prints_an_error(server, capsys, extra, tool, args, code):
    ledger = server(**extra)

    rc, out = _run(capsys, "mcp:docs", tool, "--args", json.dumps(args))

    assert (rc, out["error"]["code"]) == (1, code)
    assert not ledger.exists()


@pytest.mark.platforms("posix")
def test_a_server_that_never_answers_cannot_hold_the_script(tmp_path):
    os.mkfifo(tmp_path / "never")
    with reset_mcp_state():
        save_config({"mcp_servers": {"docs": {"command": "cat", "args": [str(tmp_path / "never")]}}})
        with pytest.raises(read.ConnectorReadError) as stopped:
            read.read_connector("mcp:docs", "echo", {"text": "x"}, timeout=3)
    assert stopped.value.code == "TIMEOUT"
