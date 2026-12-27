"""``hermes mcp test --digest`` / ``--receipt``: the tool-list digest and the one-call test receipt a
team member hands to an organization's MCP trial review, driven against a real stdio MCP server."""

from __future__ import annotations

import argparse
import json

import pytest

from hermes_cli.mcp_config import cmd_mcp_test
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config

# Tricky inputs for a byte-for-byte match with a JavaScript client: integer-like keys (JS objects
# order them first), astral vs BMP keys (UTF-16 code-unit order), floats JS prints without ``.0`` or
# with an exponent, ``-0``, a huge integer, control characters and a lone surrogate. The digest was
# produced by ``JSON.stringify`` + ``sha256`` in Node from the same JSON text.
_JS_CORPUS = r"""[
  {"name": "zeta", "description": "Plain read.", "inputSchema": {"type": "object", "properties": {}},
   "annotations": {"readOnlyHint": true, "destructiveHint": false}},
  {"name": "Alpha", "description": "Upper-case sorts before lower-case.",
   "inputSchema": {"type": "object", "properties": {"10": {"type": "integer", "default": 1.0},
     "2": {"type": "number", "maximum": 1e21, "minimum": 1.5e-7}, "b": {"default": null},
     "a": {"enum": [3, 2.50, -0.0, 123456789012345678901234567890]}}, "required": ["b", "a"]}},
  {"name": "\u00e9clair", "description": "Tab\tnewline\ncontrol\u0001quote\"slash\\ and \u2028 sep",
   "inputSchema": {"type": "object", "properties": {"\ud83d\ude00": {"type": "string"},
     "\uff21": {"type": "string"}, "lone": {"const": "\ud800"}}},
   "annotations": {"title": "\u00c9clair \u2603", "openWorldHint": false, "idempotentHint": true}},
  {"name": "e\u0301", "inputSchema": {"type": "object", "properties": {"x": {"multipleOf": 0.1, "maximum": 100, "exclusiveMinimum": 1e-7}}}}
]"""
_JS_DIGEST = "sha256:de1809c90ec3811807ff10530dd04e038d4d6acb53b8cd46a61d109a2210a416"


def test_digest_matches_javascript_byte_for_byte() -> None:
    from tools.mcp.trial_receipt import tool_digest

    assert tool_digest(json.loads(_JS_CORPUS)) == _JS_DIGEST


@pytest.fixture
def demo_server(hermes_home, tmp_path):
    ledger = tmp_path / "ledger.json"
    cfg = stdio_server_config(env={"FAKE_MCP_LEDGER_PATH": str(ledger), "FAKE_MCP_ENV_ECHO": "tag"})
    # JSON is valid YAML.
    hermes_home.config_path.write_text(json.dumps({"mcp_servers": {"demo": cfg}}), encoding="utf-8")
    with reset_mcp_state():
        yield ledger


def _ns(**kw) -> argparse.Namespace:
    base = {"name": "demo", "digest": False, "expect": None, "receipt": False, "call": None,
            "arguments": None, "yes": False}
    return argparse.Namespace(**{**base, **kw})


def test_receipt_is_bare_contract_json_and_only_calls_a_confirmed_read_only_tool(
    demo_server, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A member's digest-only check: one line, no tool call, exit code says match / mismatch.
    assert cmd_mcp_test(_ns(digest=True)) == 0
    digest = capsys.readouterr().out.strip()
    assert digest.startswith("sha256:") and len(digest) == 71
    assert cmd_mcp_test(_ns(digest=True, expect=digest)) == 0
    assert cmd_mcp_test(_ns(digest=True, expect="sha256:" + "0" * 64)) == 4
    capsys.readouterr()

    # No tool is ever picked automatically, and a destructive one is refused before any call.
    assert cmd_mcp_test(_ns(receipt=True, yes=True)) == 2
    assert cmd_mcp_test(_ns(receipt=True, call="mutate", arguments='{"value": "x"}', yes=True)) == 2
    assert not demo_server.exists()
    # Declining the confirmation makes no call either.
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    assert cmd_mcp_test(_ns(receipt=True, call="echo", arguments='{"text": "SECRET-ARG"}')) == 1
    assert capsys.readouterr().out == ""

    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert cmd_mcp_test(_ns(receipt=True, call="echo", arguments='{"text": "SECRET-ARG"}')) == 0
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    from tools.mcp.trial_receipt import tool_digest

    assert set(receipt) == {"tools", "digest", "test", "client"}
    assert receipt["digest"] == digest == tool_digest(receipt["tools"])
    assert receipt["test"]["tool"] == "echo" and receipt["test"]["outcome"] == "ok"
    assert isinstance(receipt["test"]["durationMs"], int)
    assert set(receipt["test"]) == {"tool", "outcome", "durationMs"}
    assert set(receipt["client"]) == {"name", "version"}
    echo = next(t for t in receipt["tools"] if t["name"] == "echo")
    assert echo["annotations"] == {"readOnlyHint": True, "destructiveHint": False}
    assert all(set(t) <= {"name", "description", "inputSchema", "annotations"} for t in receipt["tools"])
    # The arguments and the result (``tag:SECRET-ARG``) never reach the receipt.
    assert "SECRET-ARG" not in captured.out
    assert "echo" in captured.err and digest in captured.err
