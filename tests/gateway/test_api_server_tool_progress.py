"""Streaming surfaces surface tool-argument generation to API clients.

While the model streams tool-call arguments no content delta and no tool
lifecycle event is produced; these tests cover the ``preparing`` /
``tool.generating`` signal on Chat Completions, Responses and ``/v1/runs``.
"""

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tests.gateway.test_api_server import _create_app, _make_adapter
from tests.gateway.test_api_server_runs import _create_runs_app


@pytest.fixture
def adapter():
    return _make_adapter()


@pytest.mark.asyncio
async def test_chat_completions_stream_emits_tool_preparing_event(adapter):
    """``tool_gen_callback`` fires → ``status: preparing`` progress event.

    While the model streams tool-call arguments (potentially tens of
    KB for e.g. write_file), no content delta and no tool lifecycle
    event is produced; without a ``preparing`` signal SSE clients
    cannot distinguish generation from a stalled connection.  The
    event intentionally carries no ``toolCallId`` (unknowable until
    argument generation completes), and internal tools are filtered.
    """
    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        async def _mock_run_agent(**kwargs):
            gen_cb = kwargs.get("tool_gen_callback")
            ts_cb = kwargs.get("tool_start_callback")
            cb = kwargs.get("stream_delta_callback")
            if gen_cb:
                gen_cb("_thinking")      # internal — must be filtered
                gen_cb("write_file")     # real tool — must surface
            if ts_cb:
                ts_cb("call_write_1", "write_file", {"path": "/tmp/a", "content": "..."})
            if cb:
                await asyncio.sleep(0)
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
                    "messages": [{"role": "user", "content": "write"}],
                    "stream": True,
                },
            )
            assert resp.status == 200
            body = await resp.text()

        events = []
        lines = body.splitlines()
        for i, line in enumerate(lines):
            if line.strip() != "event: hermes.tool.progress":
                continue
            for follow in lines[i + 1: i + 4]:
                if follow.startswith("data: "):
                    events.append(json.loads(follow[len("data: "):]))
                    break

        preparing = [e for e in events if e.get("status") == "preparing"]
        assert len(preparing) == 1, f"expected exactly 1 preparing event, got {events}"
        assert preparing[0]["tool"] == "write_file"
        assert "emoji" in preparing[0]
        # No call id exists during argument generation — clients must
        # not be invited to correlate.
        assert "toolCallId" not in preparing[0]
        # Internal tool filtered at the source.
        assert all(e.get("tool") != "_thinking" for e in events)


@pytest.mark.asyncio
async def test_responses_stream_emits_tool_preparing_event(adapter):
    """``/v1/responses`` surfaces tool-argument generation as ``hermes.tool.progress``.

    The Responses spec has no event for the window between reasoning/content and a
    ``function_call`` item, so a large argument payload leaves clients with no signal.
    Mirror Chat Completions: a custom ``status: preparing`` frame before the call id
    exists, with internal tools filtered.
    """
    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        async def _mock_run_agent(**kwargs):
            gen_cb = kwargs.get("tool_gen_callback")
            ts_cb = kwargs.get("tool_start_callback")
            cb = kwargs.get("stream_delta_callback")
            if gen_cb:
                gen_cb("_thinking")      # internal — must be filtered
                gen_cb("write_file")     # real tool — must surface
            if ts_cb:
                ts_cb("call_write_1", "write_file", {"path": "/tmp/a", "content": "..."})
            if cb:
                await asyncio.sleep(0)
                cb("done.")
            return (
                {"final_response": "done.", "messages": [], "api_calls": 1},
                {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            )

        with patch.object(adapter, "_run_agent", side_effect=_mock_run_agent):
            resp = await cli.post(
                "/v1/responses",
                json={"model": "hermes-agent", "input": "write", "stream": True},
            )
            assert resp.status == 200
            body = await resp.text()

        events = []
        lines = body.splitlines()
        for i, line in enumerate(lines):
            if line.strip() != "event: hermes.tool.progress":
                continue
            for follow in lines[i + 1: i + 4]:
                if follow.startswith("data: "):
                    events.append(json.loads(follow[len("data: "):]))
                    break

        preparing = [e for e in events if e.get("status") == "preparing"]
        assert len(preparing) == 1, f"expected exactly 1 preparing event, got {events}"
        assert preparing[0]["tool"] == "write_file"
        assert "emoji" in preparing[0]
        assert "toolCallId" not in preparing[0]
        assert "tool_call_id" not in preparing[0]
        assert all(e.get("tool") != "_thinking" for e in events)
        # The spec-native lifecycle still follows.
        assert "response.output_item.added" in body
        assert '"name": "write_file"' in body


@pytest.mark.asyncio
async def test_run_events_stream_includes_tool_generating(adapter):
    """tool_gen_callback fires → ``tool.generating`` event on the run stream.

    Large tool-call argument payloads (e.g. a 45 KB write_file) can
    take tens of seconds to generate; without this event subscribers
    see no activity between reasoning/message deltas and tool.started
    and cannot tell generation apart from a stalled run.  Internal
    tools (``_`` prefix) are filtered.
    """
    app = _create_runs_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        captured: dict = {}

        def _fake_create(**kwargs):
            captured.update(kwargs)
            mock_agent = MagicMock()

            def _run(user_message=None, conversation_history=None, task_id=None):
                cb = captured.get("tool_gen_callback")
                if cb:
                    cb("_thinking")   # internal — must be filtered
                    cb("write_file")  # real tool — must surface
                return {"final_response": "ok"}

            mock_agent.run_conversation.side_effect = _run
            mock_agent.session_prompt_tokens = 1
            mock_agent.session_completion_tokens = 1
            mock_agent.session_total_tokens = 2
            return mock_agent

        with patch.object(adapter, "_create_agent", side_effect=_fake_create):
            resp = await cli.post("/v1/runs", json={"input": "write"})
            assert resp.status == 202
            run_id = (await resp.json())["run_id"]

            events_resp = await cli.get(f"/v1/runs/{run_id}/events")
            assert events_resp.status == 200
            body = await events_resp.text()

        assert '"event": "tool.generating"' in body
        assert '"tool": "write_file"' in body
        assert "_thinking" not in body
