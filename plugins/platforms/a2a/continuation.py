"""Explicit task references and atomic admission of a new execution attempt."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
import hashlib
from functools import partial
from typing import Any, cast

from . import protocol, security


def validate_identifiers(params: dict[str, object]) -> dict[str, int | str] | None:
    message = params.get("message")
    if not isinstance(message, dict):
        return {"code": protocol.ERR_INVALID_PARAMS, "message": "message must be an object"}
    for key in ("taskId", "contextId", "messageId"):
        if key in message and (not isinstance(message[key], str) or not message[key]):
            return {"code": protocol.ERR_INVALID_PARAMS, "message": f"{key} must be a nonempty string"}
    if "contextId" in params and (not isinstance(params["contextId"], str) or not params["contextId"]):
        return {"code": protocol.ERR_INVALID_PARAMS, "message": "contextId must be a nonempty string"}
    for fields, keys in ((message, ("taskId", "contextId", "messageId")), (params, ("contextId",))):
        for key in keys:
            if key in fields:
                try:
                    cast(str, fields[key]).encode("utf-8")
                except UnicodeEncodeError:
                    return {"code": protocol.ERR_INVALID_PARAMS, "message": f"{key} must be valid Unicode"}
    return None


def prepare_continuation(adapter, params: dict[str, object], peer: str,
                         agent: dict[str, object], generation: int):
    message = cast(dict[str, object], params["message"])
    task_id = cast(str, message["taskId"])
    scope = adapter._task_scope(agent, peer)
    adapter._expire_waits()
    rec = adapter.tasks.get_scoped(task_id, scope)
    if rec is None:
        return _error(protocol.ERR_TASK_NOT_FOUND, "task not found")
    context_id = cast(str | None, message.get("contextId", params.get("contextId")))
    if context_id is not None and context_id != rec["context_id"]:
        return _error(protocol.ERR_INVALID_PARAMS, "contextId does not match task")
    text = protocol.extract_text(params)
    if not text:
        return _error(protocol.ERR_INVALID_PARAMS, "continuation requires input")
    input_id = ""
    recorded: Future[bool] | None = None

    def queue_input(attempt_id: str, context_id: str) -> None:
        nonlocal input_id, recorded
        input_id = "a2a-msg:" + hashlib.sha256(
            f'{context_id}\0{message.get("messageId", attempt_id)}'.encode()).hexdigest()

        def append() -> bool:
            security.audit("inbound", peer, task_id, text)
            return protocol.persist_message(context_id, "user", text, task_id, input_id=input_id)

        recorded = adapter._profile_context.copy().run(adapter._completion_io.record_input, attempt_id, append)

    rec, future, error, retry = _admit(adapter, task_id, context_id, scope, generation,
                                        cast(str, message.get("messageId", "")), forwarded=not agent.get("local", True),
                                        queue_input=queue_input)
    if error:
        return _error(error, "task cannot accept continuation")
    rec = cast(dict[str, Any], rec)
    if retry:
        return None, {"task_id": task_id, "context_id": rec["context_id"], "future": future,
                      "created_iso": rec["created_iso"], "initial_snapshot": rec}
    protocol.metrics.inbound_total += 1
    adapter._register_inline_push(task_id, params, agent=agent, peer=peer)
    return adapter._dispatch_prepared(rec, params, peer, agent, security.wrap_inbound(peer, text),
                                      generation, input_id, future, recorded=recorded)


def _admit(adapter, task_id: str, context_id: str | None,
           scope: protocol.TaskScope, generation: int, message_id: str, *, forwarded: bool = False,
           queue_input: Callable[[str, str], None] | None = None,
           ) -> tuple[dict[str, Any] | None, protocol.AttemptWatcher | None, int | None, bool]:
    with adapter._pending_lock:
        if adapter._admission_closed or adapter._generation != generation:
            return None, None, protocol.ERR_UNSUPPORTED_OPERATION, False
        rec, future, error, retry = adapter.tasks.resume(
            task_id, context_id, scope, partial(_reserve_attempt, adapter, queue_input), message_id, forwarded=forwarded)
        if error or retry:
            return rec, future, error, retry
        rec = cast(dict[str, Any], rec)
        future = cast(protocol.AttemptWatcher, future)
        attempt_id = rec["attempt_id"]
        adapter._register_pending(task_id, rec["context_id"], attempt_id, future)
        return rec, future, None, False


def _reserve_attempt(adapter, queue_input: Callable[[str, str], None] | None,
                     attempt_id: str, context_id: str) -> int | None:
    if not adapter._completion_io.reserve(attempt_id):
        return protocol.ERR_RATE_LIMITED
    try:
        admitted = adapter._turns.admit(context_id, protocol.max_pingpong_turns(),
                                       partial(queue_input, attempt_id, context_id) if queue_input else None)
    except Exception:
        adapter._completion_io.release_reservation(attempt_id)
        raise
    if not admitted:
        adapter._completion_io.release_reservation(attempt_id)
        protocol.metrics.anti_loop_triggers += 1
        return protocol.ERR_UNSUPPORTED_OPERATION
    return None


def _error(code: int, message: str) -> tuple[dict[str, dict[str, int | str]], None]:
    return {"error": {"code": code, "message": message}}, None
