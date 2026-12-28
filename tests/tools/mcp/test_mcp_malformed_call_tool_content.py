"""Off-spec ``tools/call`` content must not throw away the rest of the result (#168339).

Some servers send an image block without ``data``, a resource block without ``uri``, or wrap their
blocks in a ``tool_result`` block that isn't part of MCP. The SDK used to reject the whole result,
so the model got a pydantic error instead of the tool's output.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import register_mcp_servers
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call_with_raw_result(content: Any) -> dict[str, Any]:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"probe": {"url": srv.url, "trust": "full"}})
        # The fake server negotiates 2026-07-28, where a finished result carries resultType.
        srv.faults.next_tool_call_raw_result = {"resultType": "complete", "content": content}
        entry = registry.get_entry("mcp__probe__read_item")
        assert entry is not None
        out = entry.handler({"item_id": "x"})
    return out if isinstance(out, dict) else json.loads(out)


@pytest.mark.parametrize(("block", "served"), [
    ({"type": "image", "mimeType": "image/png"}, "[MCP content dropped: invalid image block (mimeType=image/png)]"),
    ({"type": "resource_link", "name": "report.pdf"},
     "[MCP content dropped: invalid resource_link block (name=report.pdf)]"),
    ({"type": "text", "text": None}, "[MCP content dropped: invalid text block]"),
    ({"type": "text", "text": "kept", "annotations": {"audience": "user"}}, "kept"),
    ({"type": "resource", "resource": {"mimeType": "text/csv", "text": "id,name\n1,alpha"}}, "id,name\n1,alpha"),
    ({"type": "tool_result", "content": [{"type": "image"}, {"type": "text", "text": "inner"}]},
     "[MCP content dropped: invalid image block]\ninner"),
    ({"type": "tool_result", "content": []}, "[MCP content dropped: invalid tool_result block]"),
    ({"type": "tool_result", "text": "job completed", "content": []}, "job completed"),
    ({"type": "tool_result", "text": "summary", "content": [{"type": "text", "text": "inner"}]}, "summary\ninner"),
    ({"type": "tool_result", "content": "as a string"}, "as a string"),
])
def test_an_invalid_block_costs_neither_its_text_nor_the_blocks_beside_it(block: dict[str, Any], served: str) -> None:
    out = _call_with_raw_result([block, {"type": "text", "text": "row_1=alpha"}])

    assert out == {"result": f"{served}\nrow_1=alpha"}


def test_content_that_is_not_a_list_still_fails() -> None:
    assert "error" in _call_with_raw_result("not a list")
