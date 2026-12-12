"""Off-spec ``tools/call`` content must not throw away the rest of the result (#168339).

Some servers send an image block without ``data`` next to real text, or wrap their blocks in a
``tool_result`` block that isn't part of MCP. The SDK used to reject the whole result, so the model
got a pydantic traceback instead of the tool's output.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.handlers import _repair_call_tool_content
from tools.mcp.manager import register_mcp_servers
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call_with_raw_result(content: list[dict[str, Any]]) -> dict[str, Any]:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"probe": {"url": srv.url, "trust": "full"}})
        # The fake server negotiates 2026-07-28, where a finished result carries resultType.
        srv.faults.next_tool_call_raw_result = {"resultType": "complete", "content": content}
        entry = registry.get_entry("mcp__probe__read_item")
        assert entry is not None
        out = entry.handler({"item_id": "x"})
    return out if isinstance(out, dict) else json.loads(out)


def test_image_block_without_data_is_dropped_and_sibling_text_survives() -> None:
    out = _call_with_raw_result([
        {"type": "image", "mimeType": "image/png"},
        {"type": "text", "text": "row_1=alpha, row_2=beta"},
    ])

    assert "error" not in out
    assert out["result"] == "row_1=alpha, row_2=beta"


def test_nested_tool_result_block_is_unwrapped() -> None:
    out = _call_with_raw_result(
        [{"type": "tool_result", "content": [{"type": "text", "text": "Message delivered."}]}],
    )

    assert "error" not in out
    assert out["result"] == "Message delivered."


def test_result_that_cannot_be_repaired_still_fails() -> None:
    # A text block with no text has nothing to salvage, so the SDK error should still come through.
    out = _call_with_raw_result([{"type": "text"}])

    assert "error" in out


def test_repair_leaves_spec_content_alone() -> None:
    valid = {"content": [{"type": "text", "text": "ok"}, {"type": "image", "data": "aGk=", "mimeType": "image/png"}]}
    assert _repair_call_tool_content(valid) is None
    assert _repair_call_tool_content({"content": "not a list"}) is None
    assert _repair_call_tool_content(None) is None


def test_repair_counts_and_recurses() -> None:
    raw = {
        "isError": False,
        "content": [
            {"type": "audio", "mimeType": "audio/wav"},
            {"type": "tool_result", "content": [
                {"type": "image", "mimeType": "image/png"},
                {"type": "text", "text": "inner"},
            ]},
        ],
    }

    fixed, dropped, flattened = _repair_call_tool_content(raw)

    assert fixed == {"isError": False, "content": [{"type": "text", "text": "inner"}]}
    assert (dropped, flattened) == (2, 1)
    assert raw["content"][0]["type"] == "audio", "the original payload must not be mutated"
