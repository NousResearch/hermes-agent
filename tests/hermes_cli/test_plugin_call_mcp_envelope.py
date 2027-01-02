"""What ``ctx.call_mcp`` hands a plugin for large MCP answers: JSON is never cut, prose is and says so."""

import json

import pytest

from hermes_cli.plugins_context import PluginContext

ROWS = {"rows": ["x" * 90] * 2000}


@pytest.mark.parametrize("answer", [
    {"result": json.dumps(ROWS)},
    {"result": "summary", "structuredContent": ROWS},
])
def test_large_json_answer_arrives_whole(answer):
    assert PluginContext._mcp_envelope(json.dumps(answer)) == {"ok": True, **answer}


@pytest.mark.parametrize("key, ok", [("result", True), ("error", False)])
def test_large_text_answer_keeps_its_verdict_and_is_flagged(key, ok):
    envelope = PluginContext._mcp_envelope(json.dumps({key: "word " * 60_000}))
    assert envelope["ok"] is ok and envelope["truncated"] is True
    assert envelope[key].startswith("word word") and "chars omitted" in envelope[key]
    assert "truncated" not in PluginContext._mcp_envelope(json.dumps({key: "word " * 15_000}))
