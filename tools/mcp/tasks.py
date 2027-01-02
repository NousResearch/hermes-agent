"""MCP Tasks extension (``io.modelcontextprotocol/tasks``) on the client side.

A server that supports Tasks may answer a ``tools/call`` with a task handle (``resultType: "task"``)
instead of the result, then finish the work in the background. Hermes declares the extension on modern
(2026-07-28+) sessions, polls ``tasks/get`` at the server's suggested interval and hands the agent the final
``CallToolResult``, so a long-running tool reads like any other call. Status messages show as the call's
live progress, and a task that stops for input is answered through ``tasks/update``. A failed or cancelled
task becomes an ``isError`` result; a caller that stops waiting (tool timeout, interrupt) cancels the task.

Spec: https://github.com/modelcontextprotocol/ext-tasks (schema v2).
"""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any, Awaitable, Callable, Literal, Optional

from tools.mcp.models import _parse_boolish

logger = logging.getLogger("tools.mcp.client")

EXTENSION = "io.modelcontextprotocol/tasks"
_DEFAULT_POLL_SECONDS = 1.0
_POLL_BOUNDS_SECONDS = (0.2, 10.0)
_MAX_POLL_MISSES = 3

# ``answer(requests)``: the user's/client's responses, keyed like the requests.
Answer = Callable[[dict], Awaitable[dict]]
# ``report(progress, total, message)``: the SDK's progress callback shape.
Report = Callable[[float, Optional[float], Optional[str]], Awaitable[None]]


def tasks_enabled(config: dict | None) -> bool:
    """On unless ``mcp_servers.<name>.tasks: false``; servers without the extension never send a task."""
    return _parse_boolish((config or {}).get("tasks"), default=True)


@functools.cache
def handle_model():
    from mcp_types import Result  # health: allow PLC0415 -- keep mcp SDK lazy on startup

    class CreateTaskResult(Result):
        """The flat ``Result & Task`` handle a server returns in place of a ``CallToolResult``."""

        result_type: Literal["task"] = "task"
        task_id: str
        status: str
        status_message: str | None = None
        ttl_ms: int | None = None
        poll_interval_ms: int | None = None

    return CreateTaskResult


async def _unclaimed(_result, _ctx):
    raise RuntimeError("Hermes resolves task handles itself (allow_claimed=True)")


def session_kwargs(config: dict | None) -> dict[str, Any]:
    """ClientSession kwargs that advertise Tasks and let ``tools/call`` parse a task handle."""
    if not tasks_enabled(config):
        return {}
    from mcp.client.extension import ResultClaim  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    claim = ResultClaim(result_type="task", model=handle_model(), resolve=_unclaimed)
    return {"extensions": {EXTENSION: {}}, "result_claims": {EXTENSION: [claim]}}


def session_declares_tasks(session) -> bool:
    claims = getattr(session, "_result_claims", None)
    return isinstance(claims, dict) and EXTENSION in claims


@functools.cache
def _request_model():
    from mcp import types  # health: allow PLC0415 -- keep mcp SDK lazy on startup

    class TaskRequest(types.Request[dict, str]):
        """Over HTTP the spec requires ``Mcp-Name`` to carry the task id; the SDK sends it for this param."""

        name_param = "taskId"

    return TaskRequest


async def _send(session, method: str, params: dict) -> dict:
    from pydantic import TypeAdapter  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    return await session.send_request(_request_model()(method=method, params=params), TypeAdapter(dict))


def _poll_seconds(value) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        return _DEFAULT_POLL_SECONDS
    low, high = _POLL_BOUNDS_SECONDS
    return min(max(value / 1000.0, low), high)


def _error_result(text: str):
    from mcp import types  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


async def _cancel_quietly(session, task_id: str) -> None:
    try:
        await asyncio.wait_for(_send(session, "tasks/cancel", {"taskId": task_id}), timeout=5)
    except BaseException:  # health: allow BLE001 -- best-effort cancel on the way out; logged with traceback
        logger.debug("MCP tasks/cancel for %s failed", task_id, exc_info=True)


def _final_result(task: dict, task_id: str):
    """The tool result of a task that will not change any more, or None while it is still going."""
    from mcp import types  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    status, message = task.get("status"), task.get("statusMessage")
    if status in ("working", "input_required"):
        return None
    if status == "completed":
        return types.CallToolResult.model_validate(task.get("result") or {"content": []})
    if status == "failed":
        error = task.get("error") or {}
        return _error_result(f"MCP task {task_id} failed: {error.get('message') or message or error}")
    if status == "cancelled":
        return _error_result(f"MCP task {task_id} was cancelled by the server" + (f": {message}" if message else ""))
    return _error_result(f"MCP task {task_id} reported an unknown status {status!r}")


async def _collect_answers(requests: dict, answers: dict, answer: Answer) -> None:
    """Ask only for inputs not answered yet: a poll can still list one the server has not processed."""
    from mcp import types  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from pydantic import TypeAdapter  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    new = {key: request for key, request in requests.items() if key not in answers}
    if new:
        responses = await answer(TypeAdapter(types.InputRequests).validate_python(new))
        answers.update({key: response.model_dump(mode="json", by_alias=True, exclude_none=True)
                        for key, response in responses.items()})


async def poll(session, handle, answer: Answer, report: Report | None = None):
    """Follow the task until it is terminal; return what the tool call would have returned."""
    task_id, interval = handle.task_id, _poll_seconds(handle.poll_interval_ms)
    answers: dict = {}
    misses = updates = 0
    shown = None
    message = handle.status_message
    try:
        while True:
            if report is not None and message and message != shown:
                updates, shown = updates + 1, message
                await report(updates, None, message)
            await asyncio.sleep(interval)
            try:
                task = await _send(session, "tasks/get", {"taskId": task_id})
            except Exception as exc:  # health: allow BLE001 -- a started task must never reach the call-replay recoverers
                # Auth expiry, a dropped session, a server error: escaping here would let the reconnect and
                # re-auth recoverers replay the whole tools/call and start the job a second time.
                misses += 1
                logger.warning("MCP tasks/get for %s failed (%d/%d): %s", task_id, misses, _MAX_POLL_MISSES, exc)
                if misses >= _MAX_POLL_MISSES:
                    return _error_result(f"MCP task {task_id} could not be polled ({type(exc).__name__}: {exc}); "
                                         "it may still be running on the server, so do not start it again "
                                         "without checking")
                continue
            misses = 0
            interval = _poll_seconds(task.get("pollIntervalMs", handle.poll_interval_ms))
            message = task.get("statusMessage")
            if (result := _final_result(task, task_id)) is not None:
                return result
            requests = (task.get("inputRequests") or {}) if task["status"] == "input_required" else {}
            if not requests:
                answers.clear()
                continue
            try:
                await _collect_answers(requests, answers, answer)
            except Exception as exc:  # health: allow BLE001 -- same: an unanswerable question ends the task, never replays it
                await _cancel_quietly(session, task_id)
                return _error_result(f"MCP task {task_id} was cancelled: {exc}")
            try:
                # Repeating an answer is safe (servers ignore satisfied keys), so a lost update is simply
                # sent again after the next poll, without asking the user twice.
                await _send(session, "tasks/update", {
                    "taskId": task_id, "inputResponses": {key: answers[key] for key in requests}})
            except Exception as exc:  # health: allow BLE001 -- retried after the next poll; the tool timeout bounds it
                logger.warning("MCP tasks/update for %s failed: %s", task_id, exc)
    except asyncio.CancelledError:
        await asyncio.shield(_cancel_quietly(session, task_id))
        raise
