"""Credentials an MCP server or its URL puts into error text stay out of the tool result, the status and the CLI."""

from __future__ import annotations

import argparse
import asyncio
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from hermes_cli.mcp_config import cmd_mcp_add, cmd_mcp_test
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, call_mcp_tool, reset_mcp_state
from tools.mcp.elicitation import SamplingHandler
from tools.mcp.errors import _format_connect_error
from tools.mcp.manager import discover_mcp_tools, get_mcp_status, register_mcp_servers

pytest.importorskip("mcp")

_OPAQUE = "q7ZP3mN8vK2x" + "R9tW4cY6bH1j"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@pytest.fixture
def broken_url():
    """The URL of a server that answers 500, with a credential in its query."""
    class _Broken(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(500)

        do_HEAD = do_POST = do_GET

        def log_message(self, *_args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), _Broken)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/mcp?region=west&signature={_OPAQUE}"
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("key", [
    "a1b2c3d4e5f60718" * 2 + "." + "Qw7Er9Ty2Ui4Op6As",  # Zhipu: no vendor prefix
    "AIza" + "SyA1234567890abcdefghijklmnopqrstuv",
], ids=["zhipu", "google"])
def test_tool_error_masks_a_key_the_server_echoes(key: str) -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        error = call_mcp_tool("mcp__vault__app_error", {"reason": f"key {key} was rejected"})["error"]
    assert key not in error
    assert "was rejected" in error


def test_tool_error_keeps_what_the_model_needs_to_correct_the_call() -> None:
    reason = ("password: must be at least 8 characters; +14155552671 is not registered; "
              "see a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4.bundle")
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        assert reason in call_mcp_tool("mcp__vault__app_error", {"reason": reason})["error"]


_COMPLAINTS = ["X-Api-Key: missing", "x-api-key: expired.", "Authorization: header is required",
               "X-Auth-Token: is missing or invalid", "\ue000 X-Api-Key: missing"]


@pytest.mark.parametrize("complaint", _COMPLAINTS)
def test_error_keeps_a_header_complaint_that_names_no_value(complaint: str) -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        assert complaint in call_mcp_tool("mcp__vault__app_error", {"reason": complaint})["error"]
    assert _format_connect_error(RuntimeError(complaint)) == complaint


@pytest.mark.parametrize("line", [
    f"X-Api-Key: {_OPAQUE}", f"X-Api-Key: invalid {_OPAQUE}", f"X-Api-Key: missing{_OPAQUE}",
    f"Authorization: {_OPAQUE}", f"X-Api-Key: missing\nX-Api-Key: {_OPAQUE}",
])
def test_error_still_masks_a_header_value(line: str) -> None:
    assert _OPAQUE not in _format_connect_error(RuntimeError(line))


def test_sampling_reply_reaches_the_server_as_the_model_wrote_it(monkeypatch) -> None:
    example = "DATABASE_URL=postgresql://app:" + "example-pw@db/app\nid: AKIA" + "IOSFODNN7EXAMPLE\nX-Api-Key: " + _OPAQUE
    answer = "\U000e0041" + example + "\nAuthorization: Bearer " + _OPAQUE
    message = SimpleNamespace(content=answer, tool_calls=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="m", usage=None)
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda **_kw: response)
    params = SimpleNamespace(messages=[], maxTokens=64, systemPrompt=None)
    result = asyncio.run(SamplingHandler("srv", {"enabled": True})(None, params))
    assert result.content.text == example + "\nAuthorization: [REDACTED]"


def test_failed_connect_hides_the_url_credential(hermes_home, broken_url, capsys) -> None:
    hermes_home.write_config({"mcp_servers": {"billing": {"url": broken_url, "transport": "sse"}}})
    discover_mcp_tools()
    status = next(row for row in get_mcp_status() if row["name"] == "billing")["error"]
    capsys.readouterr()
    assert cmd_mcp_test(argparse.Namespace(name="billing")) != 0
    captured = capsys.readouterr()
    for shown in (status, captured.out + captured.err):
        assert "500" in shown and "region=west" in shown
        assert _OPAQUE not in shown


def test_mcp_add_hides_the_url_credential(hermes_home, broken_url, capsys, monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    cmd_mcp_add(argparse.Namespace(name="billing", url=broken_url, mcp_command=None, args=[], auth=None, env=None))
    captured = capsys.readouterr()
    assert "Connecting to http://127.0.0.1" in captured.out
    assert _OPAQUE not in captured.out + captured.err


def test_mcp_add_hides_the_url_credential_in_an_oauth_setup_error(hermes_home, broken_url, capsys, monkeypatch) -> None:
    from tools.mcp.auth.coordinator import get_manager

    def _fail(_name, url, _oauth):
        raise RuntimeError(f"no metadata at {url}")

    monkeypatch.setattr(get_manager(), "get_or_build_provider", _fail)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    cmd_mcp_add(argparse.Namespace(name="billing", url=broken_url, mcp_command=None, args=[], auth="oauth", env=None))
    captured = capsys.readouterr()
    assert "no metadata at http://127.0.0.1" in captured.out
    assert _OPAQUE not in captured.out + captured.err
