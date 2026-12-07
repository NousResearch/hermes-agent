"""HTTP projection for Responses turns that never enter the Hermes tool loop."""

import asyncio
import time
import uuid
from collections.abc import Iterator
from typing import Any

from aiohttp import web
from openai import OpenAIError

from gateway.platforms.client_responses.input import parse_client_request


def _response_output(result: dict[str, Any], response_id: str) -> list[dict[str, Any]]:
    output = []
    if result["text"]:
        output.append({
            "id": f"msg_{response_id[5:]}", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": result["text"], "annotations": []}],
        })
    for index, call in enumerate(result["tool_calls"]):
        output.append({
            "id": f"fc_{response_id[5:]}_{index}", "type": "function_call", "status": "completed",
            "call_id": call["id"], "name": call["name"], "arguments": call["arguments"],
        })
    return output


def _item_events(index: int, item: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    pointer = {"item_id": item["id"], "output_index": index}
    added = {**item, "status": "in_progress"}
    if item["type"] == "function_call":
        yield "output_item.added", {"output_index": index, "item": {**added, "arguments": ""}}
        yield "function_call_arguments.delta", {**pointer, "delta": item["arguments"]}
        yield "function_call_arguments.done", {**pointer, "arguments": item["arguments"]}
    else:
        part = item["content"][0]
        yield "output_item.added", {"output_index": index, "item": {**added, "content": []}}
        yield "content_part.added", {**pointer, "content_index": 0, "part": {**part, "text": ""}}
        yield "output_text.delta", {**pointer, "content_index": 0, "delta": part["text"]}
        yield "output_text.done", {**pointer, "content_index": 0, "text": part["text"]}
        yield "content_part.done", {**pointer, "content_index": 0, "part": part}
    yield "output_item.done", {"output_index": index, "item": item}


def _response_events(response: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    created = {**response, "status": "in_progress", "output": [], "usage": None}
    yield "created", {"response": created}
    for index, item in enumerate(response["output"]):
        yield from _item_events(index, item)
    yield "completed", {"response": response}


async def handle_client_responses(adapter, request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
    """Validate a client transcript and project a single model response over JSON or SSE."""
    from gateway.platforms.api_server import _invalid_request

    if request.headers.get("X-Hermes-Session-Id") or request.headers.get("X-Hermes-Session-Key"):
        return _invalid_request("Hermes session headers are not supported with client-owned Responses tools")
    try:
        client_input = parse_client_request(body)
    except ValueError as exc:
        return _invalid_request(str(exc))
    route, overrides, error = adapter._select_request_route(
        body, session_id=None, gateway_session_key=None, model_alias=body.get("model"),
    )
    if error is not None:
        return error
    return await _respond(adapter, request, body, client_input, route, overrides)


async def _respond(adapter, request, body, client_input, route, overrides) -> web.StreamResponse:
    from gateway.platforms.api_server import (
        _coerce_request_bool, _error_response, _idem_cache, _make_request_fingerprint, _openai_error,
    )
    from gateway.platforms.api_server_authority_runs import store_error_response
    from persistence import AuthorityRefusal

    async def infer_and_record():
        started = time.perf_counter()
        try:
            result = await adapter._run_client_responses_inference(client_input, route=route, overrides=overrides)
            adapter._record_api_metrics(result["usage"], time.perf_counter() - started)
            return result
        finally:
            adapter._inflight_agent_runs -= 1

    async def compute():
        adapter._activate_admitted_request()
        adapter._inflight_agent_runs += 1
        # Keep the inference and its drain reservation alive until provider work ends.
        task = asyncio.create_task(infer_and_record())
        task.add_done_callback(lambda finished: None if finished.cancelled() else finished.exception())
        result = await asyncio.shield(task)
        response_id = f"resp_{uuid.uuid4().hex[:28]}"
        return {
            "id": response_id, "object": "response", "status": "completed", "created_at": int(time.time()),
            "model": body.get("model") or adapter._model_name, "output": _response_output(result, response_id),
            "usage": result["usage"],
        }

    key = request.headers.get("Idempotency-Key")
    try:
        if key:
            scope = adapter._run_idempotency_scope(request)
            fingerprint = _make_request_fingerprint(body, keys=sorted(set(body) - {"stream"}))
            response = await _idem_cache.get_or_set(f"{scope}\0client-responses\0{key}", fingerprint, compute)
        else:
            response = await compute()
    except AuthorityRefusal as exc:
        return store_error_response(_openai_error, exc)
    except (ValueError, RuntimeError, OpenAIError):
        return _error_response("Client-owned Responses inference failed", 502, err_type="server_error")
    if not _coerce_request_bool(body.get("stream"), default=False):
        return web.json_response(response)
    events = []
    for sequence, (suffix, payload) in enumerate(_response_events(response)):
        event = f"response.{suffix}"
        events.append((event, {"type": event, "sequence_number": sequence, **payload}))
    return await adapter._replay_sse_responses(request, {"events": events})
