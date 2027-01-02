"""A tool lookup that misses names the session's configured MCP servers that are down (#156262)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import model_tools
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tests.waiting import wait_until
from tools.connectors.gateway.bridge import ConnectorLeg
from tools.deferral import dispatch_tool_search
from tools.mcp.manager import discover_mcp_tools, get_mcp_status, mcp_servers_down


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _lookup(tool: str, args: dict, toolsets: list[str]) -> dict:
    return json.loads(model_tools.handle_function_call(tool, args, task_id="t", enabled_toolsets=toolsets))


def test_missed_lookup_names_down_servers_in_the_sessions_toolsets(hermes_home) -> None:
    hermes_home.write_config({"mcp_servers": {
        "live": stdio_server_config(extra={"trust": "full", "idle_timeout_seconds": 1}),
        "tickets": {"command": "/nonexistent/tickets-mcp"},
        "payroll": {"command": "/nonexistent/payroll-mcp"},
    }})
    discover_mcp_tools()
    # Recycled while idle: no session now, but its next call restarts it, so it is not down.
    wait_until(lambda: not next(row for row in get_mcp_status() if row["name"] == "live")["connected"],
               timeout=15.0, what="idle stdio server recycled")
    toolsets = ["live", "tickets"]

    for tool, args in (("tool_search", {"queries": ["zzyzx reimbursement"]}),
                       ("tool_describe", {"names": ["mcp__tickets__create"]})):
        rows = _lookup(tool, args, toolsets)["unavailable_mcp_servers"]["servers"]
        assert [row["name"] for row in rows] == ["tickets"], tool  # payroll is outside this session
        assert "/nonexistent/tickets-mcp" in rows[0]["reason"]

    found = _lookup("tool_describe", {"names": ["mcp__live__echo"]}, toolsets)
    assert found["tools"] and "unavailable_mcp_servers" not in found


def test_a_hosted_app_match_does_not_hide_the_down_server() -> None:
    """ "create ticket" finds Linear while the user's own ``tickets`` server is down."""
    down = [{"name": "tickets", "reason": "lost its connection"}]
    found = json.loads(dispatch_tool_search(
        {"queries": ["linear create issue"]},
        current_tool_defs=[{"type": "function", "function": {"name": "manage_connections", "parameters": {}}}],
        connector_search=lambda _queries: ConnectorLeg(payload={
            "results": [{"use_case": "linear create issue", "tools": ["LINEAR_CREATE_ISSUE"]}],
            "schemas": {"LINEAR_CREATE_ISSUE": {
                "connector": "linear", "tool": "LINEAR_CREATE_ISSUE",
                "description": "Create a linear issue", "input_schema": {}}}}),
        down_servers=lambda: down))
    assert found["results"][0]["outcome"] == "found"
    assert found["unavailable_mcp_servers"]["servers"] == down


def test_a_credential_in_the_server_url_stays_out_of_the_reason(hermes_home) -> None:
    class _Broken(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(500)

        do_HEAD = do_POST = do_GET

        def log_message(self, *_args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), _Broken)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host = f"127.0.0.1:{httpd.server_address[1]}"
    try:
        hermes_home.write_config({"mcp_servers": {"billing": {
            "url": f"http://acct:hunter2@{host}/s/opaque9f3k/mcp?auth=qwerty77", "transport": "sse"}}})
        discover_mcp_tools()
        reason = mcp_servers_down(lambda _name: True)[0]["reason"]
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert "500" in reason and host in reason
    assert not [secret for secret in ("hunter2", "opaque9f3k", "qwerty77") if secret in reason]
