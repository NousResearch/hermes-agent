"""Incremental client-owned Responses regression for #165240."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


async def _read_event(response):
    while line := await response.content.readline():
        if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
            return json.loads(line[6:])
    raise AssertionError("Responses stream ended before the expected event")


@pytest.mark.asyncio
async def test_provider_deltas_arrive_before_completion_and_replay_keeps_call_id(monkeypatch):
    started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    requests = []

    async def completion(request):
        body = await request.json()
        requests.append(body)
        if len(requests) > 1:
            return web.json_response({
                "id": "chatcmpl-replay", "object": "chat.completion", "created": 1, "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Workspace confirmed."},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 23, "completion_tokens": 5, "total_tokens": 28},
            })

        if not body.get("stream"):
            started.set()
            await release.wait()
            return web.json_response({
                "id": "chatcmpl-buffered", "object": "chat.completion", "created": 1, "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Buffered"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 4, "total_tokens": 21},
            })

        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)

        async def emit(delta, finish_reason=None, usage=None):
            choices = [{"index": 0, "delta": delta, "finish_reason": finish_reason}] if delta or finish_reason else []
            payload = {"id": "chatcmpl-stream", "object": "chat.completion.chunk", "created": 1,
                       "model": "test-model", "choices": choices}
            if usage:
                payload["usage"] = usage
            await stream.write(("data: " + json.dumps(payload) + "\n\n").encode())

        await emit({"role": "assistant", "content": "Inspecting "})
        await emit({"tool_calls": [{"index": 0, "id": "call_windows", "type": "function",
                                    "function": {"name": "terminal", "arguments": '{"command":'}}]})
        started.set()
        await release.wait()
        await emit({"content": "workspace."})
        await emit({"tool_calls": [{"index": 0, "function": {"arguments": '"Get-Location"}'}}]})
        await emit({}, "tool_calls")
        await emit({}, usage={"prompt_tokens": 17, "completion_tokens": 4, "total_tokens": 21})
        finished.set()
        await stream.write(b"data: [DONE]\n\n")
        return stream

    provider = web.Application()
    provider.router.add_post("/v1/chat/completions", completion)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={
        "key": "gateway-stream-test-key", "responses_client_tools": True,
    }))
    monkeypatch.setattr(adapter, "_run_agent", AsyncMock(side_effect=AssertionError("Client tools ran in Hermes")))
    app = web.Application()
    app.router.add_post("/v1/responses", adapter._handle_responses)
    function = {"type": "function", "name": "terminal", "parameters": {"type": "object", "properties": {
        "command": {"type": "string"},
    }}}
    user = {"role": "user", "content": "Read the workspace name."}
    body = {"model": "hermes-agent", "store": False, "tools": [function]}
    headers = {"Authorization": "Bearer gateway-stream-test-key"}
    stream_headers = {**headers, "Idempotency-Key": "stream-contract-regression"}

    async with TestServer(provider) as upstream, TestClient(TestServer(app)) as client:
        monkeypatch.setattr("gateway.platforms.client_responses.inference._resolve_runtime_agent_kwargs", lambda: {
            "model": "test-model", "provider": "openai", "api_mode": "chat_completions",
            "api_key": "upstream-fixture-key", "base_url": str(upstream.make_url("/v1/")),
        })
        pending = asyncio.create_task(client.post("/v1/responses", headers=stream_headers, json={
            **body, "input": [user], "stream": True,
        }))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            first = await asyncio.wait_for(asyncio.shield(pending), timeout=5)
            assert first.status == 200
            events, kinds = [], set()

            async def receive_early_deltas():
                while kinds != {"response.output_text.delta", "response.function_call_arguments.delta"}:
                    event = await _read_event(first)
                    events.append(event)
                    if event["type"] in {"response.output_text.delta", "response.function_call_arguments.delta"}:
                        kinds.add(event["type"])

            await asyncio.wait_for(receive_early_deltas(), timeout=5)
            assert not finished.is_set()
            assert next(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "Inspecting "
            assert next(e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta") == '{"command":'
        finally:
            release.set()
            await asyncio.wait_for(asyncio.shield(pending), timeout=5)

        while not events or events[-1]["type"] != "response.completed":
            events.append(await asyncio.wait_for(_read_event(first), timeout=5))
        completed = events[-1]["response"]
        assert completed["usage"] == {"input_tokens": 17, "output_tokens": 4, "total_tokens": 21}
        assistant, call = completed["output"]
        assert assistant["content"][0]["text"] == "Inspecting workspace."
        assert (call["call_id"], call["name"], call["arguments"]) == (
            "call_windows", "terminal", '{"command":"Get-Location"}',
        )
        argument_deltas = [event for event in events if event["type"] == "response.function_call_arguments.delta"]
        assert {event["item_id"] for event in argument_deltas} == {call["id"]}
        assert {event["output_index"] for event in argument_deltas} == {1}
        assert "".join(event["delta"] for event in argument_deltas) == '{"command":"Get-Location"}'
        cached = await client.post("/v1/responses", headers=stream_headers, json={
            **body, "input": [user], "stream": True,
        })
        cached_events = []
        while not cached_events or cached_events[-1]["type"] != "response.completed":
            cached_events.append(await asyncio.wait_for(_read_event(cached), timeout=5))
        assert cached_events[-1]["response"] == completed
        assert len(requests) == 1
        second = await client.post("/v1/responses", headers=headers, json={
            **body, "input": [user, assistant, call, {
                "type": "function_call_output", "call_id": "call_windows", "output": "C:\\dev\\workspace",
            }],
        })
        data = await second.json()
        assert second.status == 200, data
        assert data["usage"] == {"input_tokens": 23, "output_tokens": 5, "total_tokens": 28}
        assert data["output"][0]["content"][0]["text"] == "Workspace confirmed."

    assert len(requests) == 2
    assert requests[0]["stream"] is True
    assert requests[1]["messages"][-1] == {
        "role": "tool", "tool_call_id": "call_windows", "content": "C:\\dev\\workspace",
    }
    assert adapter._metrics_requests_today == 2
    assert adapter._metrics_tokens_today == 49


@pytest.mark.asyncio
async def test_provider_error_after_first_delta_terminates_stream_as_failed(monkeypatch):
    release = asyncio.Event()

    async def completion(request):
        await request.json()
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        delta = {"id": "chatcmpl-failure", "object": "chat.completion.chunk", "created": 1,
                 "model": "test-model", "choices": [{"index": 0, "delta": {"content": "Started"},
                                                    "finish_reason": None}]}
        await stream.write(("data: " + json.dumps(delta) + "\n\n").encode())
        await release.wait()
        error = {"error": {"message": "upstream-fixture-secret", "type": "server_error"}}
        await stream.write(("data: " + json.dumps(error) + "\n\n").encode())
        return stream

    provider = web.Application()
    provider.router.add_post("/v1/chat/completions", completion)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"responses_client_tools": True}))
    app = web.Application()
    app.router.add_post("/v1/responses", adapter._handle_responses)
    async with TestServer(provider) as upstream, TestClient(TestServer(app)) as client:
        monkeypatch.setattr("gateway.platforms.client_responses.inference._resolve_runtime_agent_kwargs", lambda: {
            "model": "test-model", "provider": "openai", "api_mode": "chat_completions",
            "api_key": "upstream-fixture-key", "base_url": str(upstream.make_url("/v1/")),
        })
        pending = asyncio.create_task(client.post("/v1/responses", json={"input": "Hello", "stream": True}))
        try:
            response = await asyncio.wait_for(asyncio.shield(pending), timeout=5)
            assert response.status == 200
            events = []
            while not events or events[-1]["type"] != "response.output_text.delta":
                events.append(await asyncio.wait_for(_read_event(response), timeout=5))
            assert events[-1]["delta"] == "Started"
        finally:
            release.set()
            await asyncio.wait_for(asyncio.shield(pending), timeout=5)
        while events[-1]["type"] != "response.failed":
            events.append(await asyncio.wait_for(_read_event(response), timeout=5))
        assert events[-1]["response"]["status"] == "failed"
        assert all(event["type"] != "response.completed" for event in events)
        assert "upstream-fixture-secret" not in json.dumps(events)
