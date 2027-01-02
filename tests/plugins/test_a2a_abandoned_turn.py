"""A2A: a turn abandoned from a finalizer must not take the next same-context request's answer
(Bear #174417 finding 5011447944)."""
import asyncio
import json
import threading
import urllib.request
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import abandon_processing
from plugins.platforms.a2a import continuation, protocol
from plugins.platforms.a2a.adapter import A2AAdapter
from tests.loopback_ports import listen_port

_ABANDONED = (protocol.STATE_FAILED, "[agent processing abandoned]")


def _event(task_id, context_id):
    return SimpleNamespace(message_id=task_id, source=SimpleNamespace(chat_id=context_id))


def _admit(adapter, task_id):
    adapter.tasks.create(task_id, "ctx", "peer")
    future = adapter._add_pending(task_id, "ctx")
    assert isinstance(future, protocol.AttemptWatcher)
    return future


def _post(url, text, ctx):
    body = {"jsonrpc": "2.0", "id": "1", "method": "message/send",
            "params": {"message": protocol.text_message(protocol.ROLE_USER, text, context_id=ctx)}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        task = json.loads(r.read().decode())["result"]
    return task["status"]["state"], protocol.extract_text(task["status"].get("message") or {}) or "".join(
        protocol.extract_text(a) for a in task.get("artifacts") or [])


def test_next_request_in_the_context_gets_its_own_answer_over_http(monkeypatch):
    monkeypatch.setenv("A2A_REPLY_TIMEOUT", "4")
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    port = listen_port()
    monkeypatch.setenv("A2A_PORT", str(port))
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"port": port}))
    first_dispatched = threading.Event()

    async def handle(event):
        if "first" in event.text:  # the turn's coroutine is finalized without a reply
            abandon_processing(adapter, event)
            first_dispatched.set()
        else:
            await adapter.send(event.source.chat_id, "answer-2", metadata={"notify": True})

    adapter.handle_message = handle  # type: ignore[method-assign]
    adapter._message_handler = object()
    url = f"http://127.0.0.1:{port}/"

    async def run():
        assert await adapter.connect()
        try:
            first = asyncio.create_task(asyncio.to_thread(_post, url, "first", "ctx-abandon"))
            assert await asyncio.to_thread(first_dispatched.wait, 10)
            second = await asyncio.to_thread(_post, url, "second", "ctx-abandon")
            return await first, second
        finally:
            await adapter.disconnect()

    first, second = asyncio.run(run())
    assert second == (protocol.STATE_COMPLETED, "answer-2")
    assert first == _ABANDONED


def test_reply_routes_past_an_abandoned_task_before_the_loop_drains_it():
    adapter = A2AAdapter(PlatformConfig(enabled=True))  # no loop: nothing scheduled
    fut1 = _admit(adapter, "task-1")
    fut2 = _admit(adapter, "task-2")
    abandon_processing(adapter, _event("task-1", "ctx"))
    assert not fut1.done()
    asyncio.run(adapter.send("ctx", "answer-2", metadata={"notify": True}))
    assert fut1.result(timeout=0) == _ABANDONED
    assert fut2.result(timeout=0) == (protocol.STATE_COMPLETED, "answer-2")


def test_finalizer_takes_no_lock():
    adapter = A2AAdapter(PlatformConfig(enabled=True))
    _admit(adapter, "task-1")
    done = threading.Event()

    def finalize_while_locked():
        with adapter._pending_lock:  # a GC finalizer can interrupt this thread here
            abandon_processing(adapter, _event("task-1", "ctx"))
            done.set()

    threading.Thread(target=finalize_while_locked, daemon=True).start()
    assert done.wait(5), "on_processing_abandoned blocked on _pending_lock"


def test_abandon_is_exact_to_the_task_and_its_context():
    adapter = A2AAdapter(PlatformConfig(enabled=True))
    fut = _admit(adapter, "task-1")
    abandon_processing(adapter, _event("task-1", "other-ctx"))
    abandon_processing(adapter, _event("task-unknown", "ctx"))
    asyncio.run(adapter.send("ctx", "answer-1", metadata={"notify": True}))
    assert fut.result(timeout=0) == (protocol.STATE_COMPLETED, "answer-1")


def test_loop_fails_the_abandoned_waiter_without_another_reply():
    adapter = A2AAdapter(PlatformConfig(enabled=True))

    async def run():
        adapter._loop = asyncio.get_running_loop()
        fut = _admit(adapter, "task-1")
        abandon_processing(adapter, _event("task-1", "ctx"))
        return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=5)

    assert asyncio.run(run()) == _ABANDONED


@pytest.mark.parametrize("abandon_current", [False, True])
def test_abandonment_targets_the_exact_continuation_attempt(abandon_current):
    adapter = A2AAdapter(PlatformConfig(enabled=True))
    _admit(adapter, "task-1")
    assert adapter._resolve_task("task-1", protocol.STATE_INPUT_REQUIRED, "question")
    scope = adapter._task_scope(None, "peer")
    rec, fut, error, retry = continuation._admit(adapter, "task-1", "ctx", scope, adapter._generation, "answer")
    assert error is None and not retry and rec is not None and fut is not None
    attempt_id = rec["attempt_id"]
    abandon_processing(adapter, _event(attempt_id if abandon_current else "task-1", "ctx"))
    asyncio.run(adapter.send("ctx", "continued", reply_to=attempt_id, metadata={"notify": True}))
    assert fut.result(timeout=0) == (_ABANDONED if abandon_current else (protocol.STATE_COMPLETED, "continued"))
