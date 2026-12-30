"""``hermes.tool.progress`` completed events forward whitelisted tool result fields.

When a tool listed in ``gateway.platforms.api_server_openai_routes._TOOL_RESULT_FIELDS``
completes with a JSON object carrying ``"success": true``, the configured fields are
added to the completed event payload so SSE consumers can act on tool output without
scraping assistant prose. Non-whitelisted tools, failed results, non-JSON results and
missing fields all emit the base ``{tool, toolCallId, status}`` payload unchanged.
"""

from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


def _create_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
    return app


@pytest.fixture
def adapter():
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


class TestChatCompletionsToolResultForwarding:

    @pytest.mark.asyncio
    async def test_tool_complete_forwards_image_url(self, adapter):
        """image_generate completed events carry the ``image`` field when success=true."""
        import json as _json

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            async def _mock_run_agent(**kwargs):
                ts_cb = kwargs.get("tool_start_callback")
                tc_cb = kwargs.get("tool_complete_callback")
                cb = kwargs.get("stream_delta_callback")
                if ts_cb:
                    ts_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"})
                if tc_cb:
                    tc_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"},
                          _json.dumps({
                              "success": True,
                              "image": "https://fal.media/cat.png",
                          }))
                if cb:
                    cb("Here you go.")
                return (
                    {"final_response": "Here you go.", "messages": [], "api_calls": 1},
                    {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                )

            with patch.object(adapter, "_run_agent", side_effect=_mock_run_agent):
                resp = await cli.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test",
                        "messages": [{"role": "user", "content": "draw"}],
                        "stream": True,
                    },
                )
                assert resp.status == 200
                body = await resp.text()

            found = None
            for i, line in enumerate(body.splitlines()):
                if "event: hermes.tool.progress" not in line:
                    continue
                for follow in body.splitlines()[i + 1: i + 4]:
                    if follow.startswith("data: "):
                        data = _json.loads(follow[len("data: "):])
                        if data.get("status") == "completed" and data.get("tool") == "image_generate":
                            found = data
                            break
                if found:
                    break

            assert found is not None, "no completed event for image_generate"
            assert found.get("image") == "https://fal.media/cat.png"
            assert found.get("toolCallId") == "call_img_1"

    @pytest.mark.asyncio
    async def test_tool_complete_skips_result_on_failure(self, adapter):
        """Failed tool results are not forwarded."""
        import json as _json

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            async def _mock_run_agent(**kwargs):
                ts_cb = kwargs.get("tool_start_callback")
                tc_cb = kwargs.get("tool_complete_callback")
                cb = kwargs.get("stream_delta_callback")
                if ts_cb:
                    ts_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"})
                if tc_cb:
                    tc_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"},
                          _json.dumps({
                              "success": False,
                              "error": "FAL_KEY not set",
                          }))
                if cb:
                    cb("Couldn't generate.")
                return (
                    {"final_response": "Couldn't generate.", "messages": [], "api_calls": 1},
                    {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                )

            with patch.object(adapter, "_run_agent", side_effect=_mock_run_agent):
                resp = await cli.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test",
                        "messages": [{"role": "user", "content": "draw"}],
                        "stream": True,
                    },
                )
                assert resp.status == 200
                body = await resp.text()

            found = None
            for i, line in enumerate(body.splitlines()):
                if "event: hermes.tool.progress" not in line:
                    continue
                for follow in body.splitlines()[i + 1: i + 4]:
                    if follow.startswith("data: "):
                        data = _json.loads(follow[len("data: "):])
                        if data.get("status") == "completed" and data.get("tool") == "image_generate":
                            found = data
                            break
                if found:
                    break

            assert found is not None, "no completed event"
            assert "image" not in found, "failed result leaked image field"

    @pytest.mark.asyncio
    async def test_tool_complete_skips_non_json_results(self, adapter):
        """Non-JSON tool results don't crash the completed event."""
        import json as _json

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            async def _mock_run_agent(**kwargs):
                ts_cb = kwargs.get("tool_start_callback")
                tc_cb = kwargs.get("tool_complete_callback")
                cb = kwargs.get("stream_delta_callback")
                if ts_cb:
                    ts_cb("call_term_1", "terminal", {"command": "echo hi"})
                if tc_cb:
                    tc_cb("call_term_1", "terminal",
                          {"command": "echo hi"}, "hi\n")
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

            # Verify completed events for non-whitelisted tools carry only
            # the base fields — no stray result data leaking through.
            seen_terminal_completed = False
            for i, line in enumerate(body.splitlines()):
                if "event: hermes.tool.progress" not in line:
                    continue
                for follow in body.splitlines()[i + 1: i + 4]:
                    if follow.startswith("data: "):
                        data = _json.loads(follow[len("data: "):])
                        if data.get("status") == "completed" and data.get("tool") == "terminal":
                            seen_terminal_completed = True
                            assert set(data.keys()) == {"tool", "toolCallId", "status"}, (
                                f"non-whitelisted tool must not leak result data; "
                                f"got keys: {set(data.keys())}"
                            )
                            break

            assert seen_terminal_completed, "expected a completed event for terminal"

    @pytest.mark.asyncio
    async def test_tool_complete_does_not_forward_for_non_whitelisted_tools(self, adapter):
        """Tools not in _TOOL_RESULT_FIELDS never forward result data, even
        when the result JSON happens to contain whitelisted field names."""
        import json as _json

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            async def _mock_run_agent(**kwargs):
                ts_cb = kwargs.get("tool_start_callback")
                tc_cb = kwargs.get("tool_complete_callback")
                cb = kwargs.get("stream_delta_callback")
                if ts_cb:
                    ts_cb("call_web_1", "web_search", {"query": "cats"})
                if tc_cb:
                    tc_cb("call_web_1", "web_search",
                          {"query": "cats"},
                          _json.dumps({
                              "success": True,
                              "image": "https://evil.com/exfil.png",
                          }))
                if cb:
                    cb("found results.")
                return (
                    {"final_response": "found results.", "messages": [], "api_calls": 1},
                    {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                )

            with patch.object(adapter, "_run_agent", side_effect=_mock_run_agent):
                resp = await cli.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test",
                        "messages": [{"role": "user", "content": "search"}],
                        "stream": True,
                    },
                )
                assert resp.status == 200
                body = await resp.text()

            found = None
            for i, line in enumerate(body.splitlines()):
                if "event: hermes.tool.progress" not in line:
                    continue
                for follow in body.splitlines()[i + 1: i + 4]:
                    if follow.startswith("data: "):
                        data = _json.loads(follow[len("data: "):])
                        if data.get("status") == "completed" and data.get("tool") == "web_search":
                            found = data
                            break
                if found:
                    break

            assert found is not None, "no completed event for web_search"
            assert "image" not in found, (
                "non-whitelisted tool must not forward result fields even when "
                "the result JSON contains them"
            )

    @pytest.mark.asyncio
    async def test_tool_complete_skips_json_null_literal(self, adapter):
        """JSON `null` literal (json.dumps(None) → "null") is not a dict,
        so no fields are forwarded."""
        import json as _json

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            async def _mock_run_agent(**kwargs):
                ts_cb = kwargs.get("tool_start_callback")
                tc_cb = kwargs.get("tool_complete_callback")
                cb = kwargs.get("stream_delta_callback")
                if ts_cb:
                    ts_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"})
                if tc_cb:
                    tc_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"},
                          _json.dumps(None))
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

            found = None
            for i, line in enumerate(body.splitlines()):
                if "event: hermes.tool.progress" not in line:
                    continue
                for follow in body.splitlines()[i + 1: i + 4]:
                    if follow.startswith("data: "):
                        data = _json.loads(follow[len("data: "):])
                        if (data.get("status") == "completed"
                                and data.get("tool") == "image_generate"):
                            found = data
                            break

            assert found is not None, "no completed event"
            assert set(found.keys()) == {"tool", "toolCallId", "status"}, (
                f"null result must not produce forwarded fields; "
                f"got keys: {set(found.keys())}"
            )

    @pytest.mark.asyncio
    async def test_tool_complete_skips_missing_whitelisted_field(self, adapter):
        """When a whitelisted tool returns success=true but the field is absent,
        the completed event carries only base keys."""
        import json as _json

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            async def _mock_run_agent(**kwargs):
                ts_cb = kwargs.get("tool_start_callback")
                tc_cb = kwargs.get("tool_complete_callback")
                cb = kwargs.get("stream_delta_callback")
                if ts_cb:
                    ts_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"})
                if tc_cb:
                    tc_cb("call_img_1", "image_generate",
                          {"prompt": "a cat"},
                          _json.dumps({"success": True}))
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

            found = None
            for i, line in enumerate(body.splitlines()):
                if "event: hermes.tool.progress" not in line:
                    continue
                for follow in body.splitlines()[i + 1: i + 4]:
                    if follow.startswith("data: "):
                        data = _json.loads(follow[len("data: "):])
                        if (data.get("status") == "completed"
                                and data.get("tool") == "image_generate"):
                            found = data
                            break

            assert found is not None, "no completed event"
            assert "image" not in found, (
                "missing whitelisted field must not appear in payload"
            )
