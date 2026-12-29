"""A generated value in the path of an MCP server URL stays out of connect errors and CLI output; the rest stays readable."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from hermes_cli.mcp_config import cmd_mcp_add, cmd_mcp_get, cmd_mcp_list, cmd_mcp_test, redact_mcp_probe_text
from hermes_cli.mcp_picker import load_picker_servers
from tests.tools.mcp.fixtures import reset_mcp_state
from tools.mcp.errors import _make_http_rejection_recorder
from tools.mcp.manager import discover_mcp_tools, get_mcp_status

pytest.importorskip("mcp")

_OPAQUE = "q7ZP3mN8vK2x" + "R9tW4cY6bH1j"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@pytest.fixture
def broken_url():
    """The URL of a server that answers 500, with a generated value in its path."""
    class _Broken(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(500)

        do_HEAD = do_POST = do_GET

        def log_message(self, *_args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), _Broken)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/s/{_OPAQUE}/mcp"
    httpd.shutdown()
    httpd.server_close()


def _listed_targets(capsys) -> dict[str, str]:
    capsys.readouterr()
    cmd_mcp_list(argparse.Namespace(as_json=True))
    return {row["name"]: row["target"] for row in json.loads(capsys.readouterr().out)}


def test_failed_connect_hides_the_path_value(hermes_home, broken_url, capsys) -> None:
    hermes_home.write_config({"mcp_servers": {"billing": {"url": broken_url, "transport": "sse"}}})
    discover_mcp_tools()
    status = next(row for row in get_mcp_status() if row["name"] == "billing")["error"]
    capsys.readouterr()
    assert cmd_mcp_test(argparse.Namespace(name="billing")) != 0
    captured = capsys.readouterr()
    for shown in (status, captured.out + captured.err):
        assert "500" in shown and "/s/***/mcp" in shown
        assert _OPAQUE not in shown


def test_mcp_add_hides_the_path_value(hermes_home, broken_url, capsys, monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    cmd_mcp_add(argparse.Namespace(name="billing", url=broken_url, mcp_command=None, args=[], auth=None, env=None))
    captured = capsys.readouterr()
    assert "/s/***/mcp" in captured.out
    assert _OPAQUE not in captured.out + captured.err


def test_list_get_and_picker_hide_the_path_value(hermes_home, capsys) -> None:
    url, masked = f"https://m.test/s/{_OPAQUE}/mcp", "https://m.test/s/***/mcp"
    hermes_home.write_config({"mcp_servers": {
        "billing": {"url": url, "enabled": False},
        "bridge": {"command": "npx", "args": [url], "enabled": False},
    }})
    assert _listed_targets(capsys)["billing"] == masked
    cmd_mcp_list(argparse.Namespace(as_json=False))
    table = capsys.readouterr().out
    assert f"{'billing':<16} {masked} " in table and f"{'bridge':<16} npx {masked} " in table
    cmd_mcp_get(argparse.Namespace(name="billing", probe=False, as_json=False))
    assert f"Target:    {masked}" in capsys.readouterr().out
    cmd_mcp_get(argparse.Namespace(name="bridge", probe=False, as_json=True))
    assert json.loads(capsys.readouterr().out)["args"] == [masked]
    targets = {server.name: server.target for server in load_picker_servers()}
    assert targets == {"billing": masked, "bridge": f"npx {masked}"}


def test_a_recorded_http_rejection_hides_the_path_value() -> None:
    sink: dict = {}
    request = httpx.Request("POST", f"https://m.test/s/{_OPAQUE}/mcp?region=west", json={"jsonrpc": "2.0", "id": 1})
    asyncio.run(_make_http_rejection_recorder(sink)(httpx.Response(429, request=request, content=b"Quota exceeded")))
    assert sink["url"] == "https://m.test/s/***/mcp?region=west"


@pytest.mark.parametrize("segment", [
    "30418275-9264-4173-8605-71529380461e",
    "9f86d081884c7d659a2feaa0c55ad015",
    "k3Jx-Qz8_Lm2-Vb7n-Tr5w-Yp9c-Hd4s",
    "kJxQ-zLmVb-nTrwY-pcHds-QwErT",
    "tok_4f9a2c7e1b8d3a6f5c0e",
    f"{_OPAQUE}:d8Fk5vL2",
    f"bot12@{_OPAQUE}",
    f"{_OPAQUE},d8Fk;5vL2",
], ids=["uuid", "hex", "urlsafe-with-dashes", "urlsafe-letters", "prefixed", "colon", "at-sign", "comma-semicolon"])
def test_a_generated_path_segment_is_masked(hermes_home, capsys, segment: str) -> None:
    hermes_home.write_config({"mcp_servers": {"s": {"url": f"https://mcp.example.test/api/{segment}/sse", "enabled": False}}})
    assert _listed_targets(capsys)["s"] == "https://mcp.example.test/api/***/sse"


@pytest.mark.parametrize("url", [
    "https://mcp.example.test/mcp",
    "https://mcp.example.test/sse",
    "https://mcp.example.test:8443/api/v2/mcp/",
    "https://mcp.example.test/acme-team-workspace-production-2024/mcp",
    "https://mcp.example.test/projects/12345678901234567890/mcp",
    "https://mcp.example.test/org_acme/project_alpha_2_production/report_2024_final_v2.json",
    "https://mcp.example.test/workspaces/Acme-Corp-Production-2024-Workspace/mcp",
    "https://mcp.example.test/api_v2_beta_v3_endpoint_name/streamableHttpEndpointName",
    "https://mcp.example.test/modelcontextprotocol/streamable_http_endpoint",
    "http://[::1]:9000/mcp",
])
def test_a_readable_path_stays_as_written(hermes_home, capsys, url: str) -> None:
    hermes_home.write_config({"mcp_servers": {"s": {"url": url, "enabled": False}}})
    assert _listed_targets(capsys)["s"] == url


@pytest.mark.parametrize("value", [_OPAQUE, "kJxQ-zLmVb-nTrwY-pcHds-QwErT"], ids=["run", "urlsafe"])
@pytest.mark.parametrize("text", [
    "refused (see https://m.test/s/{}). Retry 'https://m.test/{}/sse', then ask.",
    "refused \u201chttps://m.test/s/{}\u201d",
    "refused `https://m.test/s/{}`",
    "https://m.test/team's/{}/mcp",
    "https://m.test/s/{},https://m.test/s/{}",
    '{{\\"url\\": \\"https://m.test/s/{}\\"}}',
], ids=["sentence", "curly-quotes", "backticks", "apostrophe-in-path", "two-urls", "escaped-json"])
def test_only_the_value_in_a_url_is_replaced(text: str, value: str) -> None:
    assert redact_mcp_probe_text(text.format(value, value)) == text.format("***", "***")
