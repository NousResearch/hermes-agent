"""``hermes.tool.progress`` completed events forward whitelisted tool result fields.

When a tool listed in ``gateway.platforms.api_server_openai_routes._TOOL_RESULT_FIELDS``
completes with a JSON object carrying ``"success": true``, the configured fields are
added to the completed event payload so SSE consumers can act on tool output without
scraping assistant prose. URL fields (``_URL_RESULT_FIELDS``) are forwarded only when
the value is an HTTP(S) URL; host-local paths stay off the wire. Non-whitelisted tools,
failed results, malformed JSON and missing fields all emit the base
``{tool, toolCallId, status}`` payload unchanged.
"""

import json
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

BASE_PAYLOAD_KEYS = {"tool", "toolCallId", "status"}


def _create_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
    return app


async def _run_streamed_tool_complete(
    adapter: APIServerAdapter, tool_name: str, tool_args: dict, tool_result: str
) -> dict:
    """Run one streaming chat completion whose single tool completes with *tool_result*.

    Returns the ``hermes.tool.progress`` ``status=completed`` payload.
    """
    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        async def _mock_run_agent(**kwargs):
            ts_cb = kwargs.get("tool_start_callback")
            tc_cb = kwargs.get("tool_complete_callback")
            cb = kwargs.get("stream_delta_callback")
            if ts_cb:
                ts_cb("call_1", tool_name, tool_args)
            if tc_cb:
                tc_cb("call_1", tool_name, tool_args, tool_result)
            if cb:
                cb("done.")
            return (
                {"final_response": "done.", "messages": [], "api_calls": 1},
                {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            )

        with patch.object(adapter, "_run_agent", side_effect=_mock_run_agent):
            resp = await cli.post(
                "/v1/chat/completions",
                json={
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp.status == 200
            body = await resp.text()

    completed = None
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if "event: hermes.tool.progress" not in line:
            continue
        for follow in lines[i + 1: i + 4]:
            if follow.startswith("data: "):
                data = json.loads(follow[len("data: "):])
                if data.get("status") == "completed" and data.get("tool") == tool_name:
                    completed = data
                    break
        if completed is not None:
            break

    assert completed is not None, f"no completed event for {tool_name}"
    return completed


@pytest.fixture
def adapter():
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


class TestChatCompletionsToolResultForwarding:

    @pytest.mark.asyncio
    async def test_tool_complete_forwards_image_url(self, adapter):
        """image_generate completed events carry the ``image`` URL when success=true."""
        result = await _run_streamed_tool_complete(
            adapter, "image_generate", {"prompt": "a cat"},
            json.dumps({"success": True, "image": "https://fal.media/cat.png"}),
        )

        assert result.get("image") == "https://fal.media/cat.png"
        assert result.get("toolCallId") == "call_1"

    @pytest.mark.asyncio
    async def test_tool_complete_omits_local_image_path(self, adapter, tmp_path):
        """Host-local image paths are not advertised as URLs on the SSE event."""
        local_image = str(tmp_path / "generated.png")
        result = await _run_streamed_tool_complete(
            adapter, "image_generate", {"prompt": "a cat"},
            json.dumps({"success": True, "image": local_image}),
        )

        assert set(result.keys()) == BASE_PAYLOAD_KEYS

    @pytest.mark.asyncio
    async def test_tool_complete_skips_result_on_failure(self, adapter):
        """Failed tool results are not forwarded, even when an image is present."""
        result = await _run_streamed_tool_complete(
            adapter, "image_generate", {"prompt": "a cat"},
            json.dumps({
                "success": False,
                "image": "https://fal.media/cat.png",
                "error": "FAL_KEY not set",
            }),
        )

        assert set(result.keys()) == BASE_PAYLOAD_KEYS

    @pytest.mark.asyncio
    async def test_tool_complete_skips_malformed_json_results(self, adapter):
        """Malformed JSON tool results don't crash the completed event."""
        result = await _run_streamed_tool_complete(
            adapter, "image_generate", {"prompt": "a cat"}, "{not json",
        )

        assert set(result.keys()) == BASE_PAYLOAD_KEYS

    @pytest.mark.asyncio
    async def test_tool_complete_does_not_forward_for_non_whitelisted_tools(self, adapter):
        """Tools not in _TOOL_RESULT_FIELDS never forward result data, even
        when the result JSON happens to contain whitelisted field names."""
        result = await _run_streamed_tool_complete(
            adapter, "web_search", {"query": "cats"},
            json.dumps({"success": True, "image": "https://evil.com/exfil.png"}),
        )

        assert set(result.keys()) == BASE_PAYLOAD_KEYS

    @pytest.mark.asyncio
    async def test_tool_complete_skips_json_null_literal(self, adapter):
        """JSON `null` literal (json.dumps(None) → "null") is not a dict,
        so no fields are forwarded."""
        result = await _run_streamed_tool_complete(
            adapter, "image_generate", {"prompt": "a cat"}, json.dumps(None),
        )

        assert set(result.keys()) == BASE_PAYLOAD_KEYS

    @pytest.mark.asyncio
    async def test_tool_complete_skips_missing_whitelisted_field(self, adapter):
        """When a whitelisted tool returns success=true but the field is absent,
        the completed event carries only base keys."""
        result = await _run_streamed_tool_complete(
            adapter, "image_generate", {"prompt": "a cat"},
            json.dumps({"success": True}),
        )

        assert set(result.keys()) == BASE_PAYLOAD_KEYS
