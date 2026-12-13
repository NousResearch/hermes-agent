"""Off-spec ``tools/call`` content must not throw away the rest of the result (#168339).

Some servers send an image block without ``data``, a resource block without ``uri``, or wrap their
blocks in a ``tool_result`` block that isn't part of MCP. The SDK used to reject the whole result,
so the model got a pydantic traceback instead of the tool's output.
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


def test_image_block_without_data_becomes_a_notice_and_sibling_text_survives() -> None:
    out = _call_with_raw_result([
        {"type": "image", "mimeType": "image/png"},
        {"type": "text", "text": "row_1=alpha, row_2=beta"},
    ])

    assert "error" not in out
    assert out["result"] == (
        "[MCP content dropped: image block with no data (mimeType=image/png)]\n"
        "row_1=alpha, row_2=beta"
    )


def test_image_only_result_without_data_is_not_silently_empty() -> None:
    out = _call_with_raw_result([{"type": "image", "mimeType": "image/png"}])

    assert "error" not in out
    assert out["result"] == "[MCP content dropped: image block with no data (mimeType=image/png)]"


def test_embedded_resource_without_uri_keeps_its_text() -> None:
    out = _call_with_raw_result([
        {"type": "resource", "resource": {"mimeType": "text/csv", "text": "id,name\n1,alpha"}},
    ])

    assert "error" not in out
    assert out["result"] == "id,name\n1,alpha"


@pytest.mark.parametrize(("block", "notice"), [
    ({"type": "resource", "resource": {"mimeType": "application/pdf", "blob": "aGk="}},
     "[MCP content dropped: embedded resource with no uri (mimeType=application/pdf)]"),
    ({"type": "resource_link", "name": "report.pdf"},
     "[MCP content dropped: resource link with no uri (name=report.pdf)]"),
])
def test_resource_without_uri_and_no_text_becomes_a_notice(block: dict[str, Any], notice: str) -> None:
    out = _call_with_raw_result([block, {"type": "text", "text": "done"}])

    assert "error" not in out
    assert out["result"] == f"{notice}\ndone"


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
    valid = {"content": [
        {"type": "text", "text": "ok"},
        {"type": "image", "data": "aGk=", "mimeType": "image/png"},
        {"type": "resource", "resource": {"uri": "file:///a.txt", "text": "a"}},
        {"type": "resource_link", "uri": "file:///b.txt", "name": "b"},
    ]}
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

    fixed, replaced, flattened = _repair_call_tool_content(raw)

    assert fixed == {"isError": False, "content": [
        {"type": "text", "text": "[MCP content dropped: audio block with no data (mimeType=audio/wav)]"},
        {"type": "text", "text": "[MCP content dropped: image block with no data (mimeType=image/png)]"},
        {"type": "text", "text": "inner"},
    ]}
    assert (replaced, flattened) == (2, 1)
    assert raw["content"][0]["type"] == "audio", "the original payload must not be mutated"
