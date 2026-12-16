"""The tool-result cap: oversized strings are truncated, everything else passes through."""

from tools.calls import TOOL_RESULT_MAX_CHARS, _truncate_tool_result


def test_truncates_over_cap():
    out = _truncate_tool_result("x" * (TOOL_RESULT_MAX_CHARS + 250))
    assert out.startswith("x" * TOOL_RESULT_MAX_CHARS)
    assert "[OUTPUT TRUNCATED: 250 chars omitted" in out


def test_passes_short_and_non_string():
    assert _truncate_tool_result("short") == "short"
    assert _truncate_tool_result({"a": 1}) == {"a": 1}


def test_json_result_stays_valid_when_truncated():
    import json

    payload = {"success": True, "content": "y" * (TOOL_RESULT_MAX_CHARS + 500)}
    out = _truncate_tool_result(json.dumps(payload))
    parsed = json.loads(out)
    assert parsed["success"] is True
    assert "OUTPUT TRUNCATED" in parsed["content"]
    assert "OUTPUT TRUNCATED" in out
