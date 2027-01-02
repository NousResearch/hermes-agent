"""What a stdio MCP server prints to stderr reaches ``logs/mcp-stderr.log`` with credentials masked."""

import io
import re
import sys

import pytest

from agent import redact
from hermes_cli.mcp_config import _probe_single_server
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.waiting import wait_until
from tools.mcp import transport

KEY = "ghp_" + "FAKEfake0000" * 3
QUERY_VALUE = "opaque" + "Value4471"
KEY_BLOCK = "\n".join(["-----BEGIN PRIVATE" + " KEY-----", "MIIfakefakefake0001", "-----END PRIVATE" + " KEY-----"])
LINES = f"using GITHUB_TOKEN={KEY}\nGET https://api.example.com/v1?token={QUERY_VALUE}\n{KEY_BLOCK}\nlistening on stdio\n"

SERVER = """import json
import sys
sys.stderr.write(%r)
sys.stderr.flush()
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    if request["method"] == "initialize":
        result = {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fixture", "version": "1"}}
    elif request["method"] == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


def test_a_served_profiles_server_log_is_masked_by_that_profiles_setting(tmp_path, monkeypatch):
    """The launch profile switched masking off; the served profile did not, so its log is masked."""
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    server = tmp_path / "server.py"
    server.write_text(SERVER % LINES, encoding="utf-8")
    profile = tmp_path / "served"
    profile.mkdir()
    token = set_hermes_home_override(profile)
    try:
        assert _probe_single_server("fixture", {"command": sys.executable, "args": [str(server)]}) == [("echo", "Echo")]
    finally:
        reset_hermes_home_override(token)
    log = profile / "logs" / "mcp-stderr.log"
    wait_until(lambda: "listening on stdio" in log.read_text(encoding="utf-8"), timeout=10)
    transport._close_mcp_stderr_logs()
    text = log.read_text(encoding="utf-8")
    assert "listening on stdio" in text and "GITHUB_TOKEN=" in text and "https://api.example.com/v1?token=" in text
    assert [secret for secret in (KEY, QUERY_VALUE, "MIIfakefakefake0001") if secret in text] == []


@pytest.mark.parametrize("enabled", [True, False])
def test_the_setting_decides_the_log_and_the_tail_stays_raw(monkeypatch, enabled):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", enabled)
    log = io.StringIO()
    tee = transport._StderrTee(log)
    tee.sink.write(LINES.encode())
    assert tee.close() == LINES
    for secret in (KEY, QUERY_VALUE, "MIIfakefakefake0001"):
        assert (secret in log.getvalue()) is not enabled


def test_lines_after_an_empty_value_keep_their_text_and_their_stamp(monkeypatch):
    """``NAME=`` with nothing behind it ends at its own line; the next line is not its value."""
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    lines = ["API_KEY=", "starting on port 8080", "Authorization: Bearer", "2026-01-01 10:11:12,000 ready"]
    log = io.StringIO()
    tee = transport._StderrTee(log)
    tee.sink.write("\n".join([*lines, ""]).encode())
    tee.close()
    written = log.getvalue().splitlines()
    assert [line.endswith(text) for line, text in zip(written, lines, strict=True)] == [True] * 4
    assert [line for line in written if not re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} ", line)] == []
    assert written[-1] == lines[-1]
