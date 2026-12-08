"""Regression coverage for client-owned Responses function tools (#165240)."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, _api_request_profile


_FUNCTION = {
    "type": "function",
    "name": "terminal",
    "description": "A tool executed by the client.",
    "parameters": {"type": "object", "properties": {}},
}
_CALL = {"id": "call_local", "name": "terminal", "arguments": "{}"}
_USAGE = {"input_tokens": 17, "output_tokens": 4, "total_tokens": 21}
_USER = {"role": "user", "content": "Read the local workspace name."}
_RESPONSE_CALL = {
    "type": "function_call",
    "call_id": "call_local",
    "name": "terminal",
    "arguments": "{}",
}
_RESPONSE_RESULT = {"type": "function_call_output", "call_id": "call_local", "output": "workspace"}


def _sse_events(stream):
    return [json.loads(line.removeprefix("data: ")) for line in stream.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


@pytest.fixture
def client_app(monkeypatch):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"responses_client_tools": True}))
    native_run = AsyncMock(return_value=(
        {"final_response": "Server-side response", "messages": [], "api_calls": 1}, _USAGE,
    ))
    client_run = AsyncMock()
    monkeypatch.setattr(adapter, "_run_agent", native_run)
    monkeypatch.setattr(adapter, "_run_client_responses_inference", client_run, raising=False)
    app = web.Application()
    app.router.add_post("/v1/responses", adapter._handle_responses)
    return app, native_run, client_run


@pytest.mark.asyncio
async def test_stateless_responses_replays_client_result_as_tool_message(client_app):
    app, native_run, client_run = client_app
    client_run.return_value = {"text": "The workspace name is workspace.", "tool_calls": [], "usage": _USAGE}
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/v1/responses", json={
            "model": "hermes-agent",
            "store": False,
            "tools": [_FUNCTION],
            "input": [_USER, _RESPONSE_CALL, _RESPONSE_RESULT],
        })
        data = await response.json()

    assert response.status == 200, data
    assert data["status"] == "completed"
    assert data["output"][0]["content"][0]["text"] == "The workspace name is workspace."
    assert data["usage"] == _USAGE
    client_run.assert_awaited_once()
    user, call, result = client_run.await_args.args[0].messages
    assert user == _USER
    assert call["role"] == "assistant"
    assert call["tool_calls"] == [{
        "id": "call_local", "type": "function", "function": {"name": "terminal", "arguments": "{}"},
    }]
    assert result == {"role": "tool", "tool_call_id": "call_local", "content": "workspace"}
    native_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_responses_stream_emits_client_call_without_running_native_tools(client_app):
    app, native_run, client_run = client_app
    client_run.return_value = {"text": "", "tool_calls": [_CALL], "usage": _USAGE}
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/v1/responses", json={
            "model": "hermes-agent",
            "store": False,
            "stream": True,
            "tools": [_FUNCTION],
            "input": [_USER],
        })
        stream = await response.text()

    assert response.status == 200, stream
    assert response.content_type == "text/event-stream"
    events = _sse_events(stream)
    completed = next(event["response"] for event in events if event["type"] == "response.completed")
    assert completed["usage"] == _USAGE
    assert [item["type"] for item in completed["output"]] == ["function_call"]
    call = completed["output"][0]
    assert (call["call_id"], call["name"], call["arguments"]) == ("call_local", "terminal", "{}")
    assert any(event["type"] == "response.output_item.done"
               and event["item"].get("call_id") == "call_local" for event in events)
    client_run.assert_awaited_once()
    native_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_responses_round_trip_translates_client_function_through_provider(monkeypatch):
    upstream_requests = []
    first_message = {
        "role": "assistant",
        "content": "I'll read the workspace name.",
        "tool_calls": [{"id": "call_local", "type": "function", "function": {
            "name": "terminal", "arguments": "{}",
        }}],
    }

    async def completion(request):
        body = await request.json()
        upstream_requests.append((body, request.headers.get("Authorization")))
        first_turn = len(upstream_requests) == 1
        message = first_message if first_turn else {
            "role": "assistant", "content": "The workspace name is workspace.",
        }
        if body.get("stream"):
            delta = {**message, "tool_calls": [{"index": 0, **message["tool_calls"][0]}]}
            payload = {
                "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 4, "total_tokens": 21},
            }
            return web.Response(
                text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", content_type="text/event-stream",
            )
        return web.json_response({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if first_turn else "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 4, "total_tokens": 21},
        })

    provider = web.Application()
    provider.router.add_post("/v1/chat/completions", completion)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={
        "key": "gateway-test-key", "responses_client_tools": True,
    }))
    native_run = AsyncMock(side_effect=AssertionError("The Hermes agent must not run client tools"))
    monkeypatch.setattr(adapter, "_run_agent", native_run)
    app = web.Application()
    app.router.add_post("/v1/responses", adapter._handle_responses)
    async with TestServer(provider) as upstream, TestClient(TestServer(app)) as client:
        monkeypatch.setattr("gateway.platforms.client_responses.inference._resolve_runtime_agent_kwargs", lambda: {
            "model": "test-model", "provider": "openai", "api_mode": "chat_completions",
            "api_key": "upstream-test-key", "base_url": str(upstream.make_url("/v1/")),
        })
        headers = {"Authorization": "Bearer gateway-test-key"}
        body = {"model": "hermes-agent", "store": False, "tools": [_FUNCTION]}
        first = await client.post("/v1/responses", headers=headers, json={
            **body, "input": [_USER], "stream": True,
        })
        stream = await first.text()
        assert first.status == 200, stream
        assert first.content_type == "text/event-stream"
        events = _sse_events(stream)
        completed = events[-1]
        assert completed["type"] == "response.completed"
        assert completed["response"]["usage"] == _USAGE
        assistant, tool_call = completed["response"]["output"]
        assert assistant["content"][0]["text"] == first_message["content"]
        assert tool_call["type"] == "function_call"
        assert tool_call["call_id"] == "call_local"
        added = [event for event in events if event["type"] == "response.output_item.added"]
        assert [(event["output_index"], event["item"]["id"]) for event in added] == [
            (0, assistant["id"]), (1, tool_call["id"]),
        ]
        arguments_done = next(event for event in events if event["type"] == "response.function_call_arguments.done")
        assert (arguments_done["output_index"], arguments_done["item_id"], arguments_done["arguments"]) == (
            1, tool_call["id"], "{}",
        )

        second = await client.post("/v1/responses", headers=headers, json={
            **body, "input": [_USER, assistant, tool_call, _RESPONSE_RESULT],
        })
        data = await second.json()

    assert second.status == 200, data
    assert data["status"] == "completed"
    assert data["output"][0]["content"][0]["text"] == "The workspace name is workspace."
    assert data["usage"] == _USAGE
    (first_request, first_auth), (second_request, second_auth) = upstream_requests
    assert first_auth == second_auth == "Bearer upstream-test-key"
    assert first_request["model"] == second_request["model"] == "test-model"
    assert first_request["tools"] == [{"type": "function", "function": {
        "name": "terminal", "description": "A tool executed by the client.",
        "parameters": {"type": "object", "properties": {}},
    }}]
    assert second_request["messages"][-2:] == [
        {"role": "assistant", "content": None, "tool_calls": first_message["tool_calls"]},
        {"role": "tool", "tool_call_id": "call_local", "content": "workspace"},
    ]
    native_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_client_mode_does_not_cross_to_another_profile(monkeypatch, client_app):
    app, native_run, client_run = client_app
    monkeypatch.setattr("gateway.platforms.api_server._names_launch_profile", lambda profile: profile == "default")
    monkeypatch.setattr("agent.secret_scope.get_secret", lambda *_: "development-fixture-key-1234")

    async def handle_other_profile(request):
        token = _api_request_profile.set("development")
        try:
            return await next(iter(app.router.routes())).handler(request)
        finally:
            _api_request_profile.reset(token)

    shared_listener = web.Application()
    shared_listener.router.add_post("/p/development/v1/responses", handle_other_profile)
    async with TestClient(TestServer(shared_listener)) as client:
        response = await client.post(
            "/p/development/v1/responses", json={"input": "Hello", "store": False},
            headers={"Authorization": "Bearer development-fixture-key-1234"},
        )
        data = await response.json()
    assert response.status == 200, data
    assert data["output"][0]["content"][0]["text"] == "Server-side response"
    native_run.assert_awaited_once()
    client_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_client_mode_retains_concurrency_slot_until_inference_ends(monkeypatch):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"responses_client_tools": True}))
    monkeypatch.setattr(adapter, "_max_concurrent_runs", 1)
    started, release = asyncio.Event(), asyncio.Event()

    async def infer(*args, **kwargs):
        started.set()
        await release.wait()
        return {"text": "Complete", "tool_calls": [], "usage": _USAGE}

    monkeypatch.setattr(adapter, "_run_client_responses_inference", infer)
    app = web.Application()
    app.router.add_post("/v1/responses", adapter._handle_responses)
    async with TestClient(TestServer(app, handler_cancellation=True)) as client:
        pending = asyncio.create_task(client.post("/v1/responses", json={"input": "First"}))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            second = await client.post("/v1/responses", json={"input": "Second"})
            assert second.status == 429
            assert adapter.active_agent_work_count() == 1
        finally:
            release.set()
