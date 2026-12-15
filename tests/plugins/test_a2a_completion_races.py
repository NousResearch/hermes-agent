"""Retention, admission and queued execution contracts for A2A completion."""
import asyncio
import threading
import json
import io
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from gateway.platforms.event import MessageEvent
from plugins.platforms.a2a import protocol
from tests.plugins import test_a2a_completion_lifecycle as lifecycle
from tests.waiting import wait_until

adapter = lifecycle.adapter
params = lifecycle.params


def evict_outcome(store):
    for i in range(501):
        tid = f"churn-{i}"
        store.create(tid, "churn", "peer")
        store.complete(tid, protocol.STATE_COMPLETED, "done")


@pytest.mark.parametrize("mode", ["local", "forwarded_async", "forwarded_sync"])
@pytest.mark.parametrize("evict", [False, True])
def test_cancel_before_initial_admission_does_not_reserve_or_dispatch(adapter, monkeypatch, mode, evict):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False} if mode != "local" else None
    register = adapter._register_inline_push
    reserve = adapter._completion_io.reserve
    reservations = []
    calls = []
    outcomes = []
    clock = ["created"]
    monkeypatch.setattr(protocol, "now_iso", lambda: clock[0])

    def cancel_before_admission(task_id, *args, **kwargs):
        register(task_id, *args, **kwargs)
        clock[0] = "settled"
        canceled = adapter._rpc_tasks_cancel(1, {"id": task_id}, agent, peer="peer")["result"]
        assert canceled["status"] == {"state": protocol.STATE_CANCELED, "timestamp": "settled"}
        outcomes.append(canceled)
        clock[0] = "rendered"
        if evict:
            evict_outcome(adapter.tasks)
            assert adapter.tasks.get(task_id) is None

    def track_reservation(task_id):
        reservations.append(task_id)
        return reserve(task_id)

    def forward(*args, **kwargs):
        calls.append(True)
        return "unexpected", protocol.STATE_COMPLETED

    async def forward_async(*args, **kwargs):
        return forward(*args, **kwargs)

    async def handle(event):
        calls.append(True)

    monkeypatch.setattr(adapter, "_register_inline_push", cancel_before_admission)
    monkeypatch.setattr(adapter._completion_io, "reserve", track_reservation)
    monkeypatch.setattr(adapter, "_forward_to_profile", forward)
    monkeypatch.setattr(adapter, "_forward_to_profile_async", forward_async)

    async def run():
        adapter.set_message_handler(handle)
        if mode != "forwarded_sync":
            assert await adapter.connect()
        try:
            result = await asyncio.to_thread(adapter._rpc_message_send, 1, params(), "peer", agent)
            assert result["result"] == outcomes[0]
            assert not reservations
            assert not adapter._completion_io._reserved
            assert not adapter._pending and not adapter._owned_tasks
            assert not calls
        finally:
            await adapter.disconnect()

    asyncio.run(run())


def test_canceled_initial_send_uses_committed_outcome_after_retention(adapter, monkeypatch):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False}
    add_pending = adapter._add_pending
    clock = ["created"]
    calls = []
    monkeypatch.setattr(protocol, "now_iso", lambda: clock[0])

    def cancel_after_admission(task_id, *args, **kwargs):
        future = add_pending(task_id, *args, **kwargs)
        clock[0] = "settled"
        adapter._rpc_tasks_cancel(1, {"id": task_id}, agent, peer="peer")
        clock[0] = "rendered"
        evict_outcome(adapter.tasks)
        assert adapter.tasks.get(task_id) is None
        return future

    def forward(*args, **kwargs):
        calls.append(True)
        return "unexpected", protocol.STATE_COMPLETED

    monkeypatch.setattr(adapter, "_add_pending", cancel_after_admission)
    monkeypatch.setattr(adapter, "_forward_to_profile", forward)
    try:
        result = adapter._rpc_message_send(1, params(), "peer", agent)["result"]
        assert not calls
        assert result["status"] == {"state": protocol.STATE_CANCELED, "timestamp": "settled"}
        assert not adapter._pending and not adapter._owned_tasks
        assert not adapter._completion_io._reserved
    finally:
        asyncio.run(adapter.disconnect())


def test_cancel_after_admission_refusal_keeps_outcome_even_if_evicted(adapter, monkeypatch):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False}
    add_pending = adapter._add_pending
    slots = threading.BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    monkeypatch.setattr(adapter._completion_io, "_record_slots", slots)
    cancellations = []

    def refuse_then_cancel(task_id, *args, **kwargs):
        result = add_pending(task_id, *args, **kwargs)
        assert result is None
        slots.release()
        cancellations.append(adapter._rpc_tasks_cancel(1, {"id": task_id}, agent, peer="peer")["result"])
        evict_outcome(adapter.tasks)
        assert adapter.tasks.get(task_id) is None
        return result

    def reject_transport(*args, **kwargs):
        pytest.fail("a refused attempt reached transport")

    monkeypatch.setattr(adapter, "_add_pending", refuse_then_cancel)
    monkeypatch.setattr(adapter, "_forward_to_profile", reject_transport)
    try:
        sent = adapter._rpc_message_send(1, params(), "peer", agent)["result"]
        assert sent == cancellations[0]
        assert sent["status"]["state"] == protocol.STATE_CANCELED
        assert not adapter._pending and not adapter._owned_tasks
    finally:
        asyncio.run(adapter.disconnect())


def test_admission_refusal_uses_committed_failure_timestamp(adapter, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    monkeypatch.setattr(adapter._completion_io, "_record_slots", slots)
    clock = ["created"]
    monkeypatch.setattr(protocol, "now_iso", lambda: clock[0])
    complete = adapter.tasks.complete

    def commit(*args, **kwargs):
        clock[0] = "failed"
        result = complete(*args, **kwargs)
        clock[0] = "rendered"
        return result

    monkeypatch.setattr(adapter.tasks, "complete", commit)
    try:
        sent = adapter._rpc_message_send(1, params(), "peer")["result"]
        stored = adapter._rpc_tasks_get(1, {"id": sent["id"]}, peer="peer")["result"]
        assert sent["status"]["state"] == stored["status"]["state"] == protocol.STATE_FAILED
        assert sent["status"]["timestamp"] == stored["status"]["timestamp"] == "failed"
        assert "capacity exhausted" in protocol.extract_text(sent["status"]["message"])
    finally:
        slots.release()
        asyncio.run(adapter.disconnect())


def test_cancel_resumed_sync_forward_before_dispatch(adapter, monkeypatch):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False}
    adapter.tasks.create("t", "c", "peer", "dev", "dev")
    adapter._resolve_task("t", protocol.STATE_INPUT_REQUIRED, "Which?")
    register = adapter._register_inline_push
    calls = []

    def cancel(task_id, *args, **kwargs):
        register(task_id, *args, **kwargs)
        canceled = adapter._rpc_tasks_cancel(1, {"id": task_id}, agent, peer="peer")["result"]
        assert canceled["status"]["state"] == protocol.STATE_CANCELED

    def forward(*args, **kwargs):
        calls.append(True)
        return "unexpected", protocol.STATE_COMPLETED

    monkeypatch.setattr(adapter, "_register_inline_push", cancel)
    monkeypatch.setattr(adapter, "_forward_to_profile", forward)
    arguments = params("answer")
    arguments["message"].update(taskId="t", contextId="c", messageId="answer-1")
    try:
        result = adapter._rpc_message_send(1, arguments, "peer", agent)["result"]
        assert result["id"] == "t" and result["contextId"] == "c"
        assert result["status"]["state"] == protocol.STATE_CANCELED
        assert not calls
        assert not adapter._pending and not adapter._owned_tasks
    finally:
        asyncio.run(adapter.disconnect())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("resume", [False, True])
def test_queued_forward_observation_matches_get_task(adapter, monkeypatch, stream, resume):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False}
    queued = []
    observations = []
    forwarded = []
    output = io.BytesIO()
    request = params(returnImmediately=not stream)
    if resume:
        adapter.tasks.create("t", "c", "peer", "dev", "dev")
        assert adapter._resolve_task("t", protocol.STATE_INPUT_REQUIRED, "Which?")
        request["message"].update(taskId="t", messageId="answer-1")
    handler = SimpleNamespace(wfile=output, send_response=lambda *a: None,
                              send_header=lambda *a: None, end_headers=lambda: None)

    def schedule(coro, loop):
        queued.append(coro)

    async def forward(*args, **kwargs):
        task_id = next(iter(adapter._owned_tasks))
        forwarded.append(adapter._rpc_tasks_get(1, {"id": task_id}, agent, peer="peer")["result"]["status"]["state"])
        return "exact result", protocol.STATE_COMPLETED

    def release(pending, keepalive=None):
        frames = [json.loads(line[6:])["result"] for line in output.getvalue().decode().splitlines()
                  if line.startswith("data: ")]
        task = frames[0]["task"]
        observations.append((task, adapter._rpc_tasks_get(1, {"id": task["id"]}, agent, peer="peer")["result"], frames))
        asyncio.run(queued.pop())
        return pending["future"].result(timeout=0)

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", schedule)
    monkeypatch.setattr(adapter, "_forward_to_profile_async", forward)
    monkeypatch.setattr(adapter, "_await_reply", release)
    adapter._loop = object()
    try:
        if stream:
            adapter._rpc_message_stream(handler, 1, request, "peer", agent)
            task, stored, frames = observations[0]
            final = adapter._rpc_tasks_get(1, {"id": task["id"]}, agent, peer="peer")["result"]
            assert final["status"]["state"] == protocol.STATE_COMPLETED
            assert protocol.extract_text(final["artifacts"][0]) == "exact result"
            assert forwarded == [protocol.STATE_WORKING]
        else:
            task = adapter._rpc_message_send(1, request, "peer", agent)["result"]
            stored = adapter._rpc_tasks_get(1, {"id": task["id"]}, agent, peer="peer")["result"]
            frames = []
            canceled = adapter._rpc_tasks_cancel(1, {"id": task["id"]}, agent, peer="peer")["result"]
            asyncio.run(queued.pop())
            assert canceled["status"]["state"] == protocol.STATE_CANCELED
            assert not forwarded
        assert task["id"] == stored["id"] and task["contextId"] == stored["contextId"]
        assert task["status"]["state"] == stored["status"]["state"] == protocol.STATE_SUBMITTED
        assert all(frame.get("statusUpdate", {}).get("status", {}).get("state") != protocol.STATE_WORKING
                   for frame in frames)
    finally:
        for coro in queued:
            coro.close()
        adapter._loop = None
        asyncio.run(adapter.disconnect())


@pytest.mark.parametrize("evict", [False, True])
def test_immediate_send_reads_commit_without_waiting_for_notification(adapter, monkeypatch, evict):
    clock = ["created"]
    monkeypatch.setattr(protocol, "now_iso", lambda: clock[0])
    initial = adapter.tasks.create("t", "c", "peer")
    future = adapter._add_pending("t", "c")
    pending = {"task_id": "t", "context_id": "c", "future": future, "initial_snapshot": initial}
    notify = future.set_result
    queued = []

    def reject_wait(*args, **kwargs):
        pytest.fail("immediate SendMessage waited for observer notification")

    monkeypatch.setattr(future, "set_result", queued.append)
    monkeypatch.setattr(future, "result", reject_wait)
    monkeypatch.setattr(adapter, "_prepare_task", lambda *a, **kw: (None, pending))
    try:
        clock[0] = "settled"
        assert adapter._resolve_task("t", protocol.STATE_COMPLETED, "committed result")
        assert queued and not future.done()
        stored = adapter._rpc_tasks_get(1, {"id": "t"}, peer="peer")["result"]
        clock[0] = "rendered"
        if evict:
            evict_outcome(adapter.tasks)
            assert adapter.tasks.get("t") is None
        task = adapter._rpc_message_send(1, params(returnImmediately=True), "peer")["result"]
        assert (task["id"], task["contextId"]) == (stored["id"], stored["contextId"])
        assert task["status"]["state"] == stored["status"]["state"] == protocol.STATE_COMPLETED
        assert task["status"]["timestamp"] == stored["status"]["timestamp"] == "settled"
        assert protocol.extract_text(task["artifacts"][0]) == "committed result"
    finally:
        for outcome in queued:
            notify(outcome)
        asyncio.run(adapter.disconnect())


def test_immediate_sync_send_does_not_wait_when_cancel_wins_handoff(adapter, monkeypatch):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False}
    handoff = adapter.tasks.handoff_forward
    cancellations = []
    deferred = []

    def reject_wait(*args, **kwargs):
        pytest.fail("immediate SendMessage waited for observer notification")

    def reject_transport(*args, **kwargs):
        pytest.fail("a canceled attempt reached transport")

    def cancel_before_handoff(task_id, attempt_id):
        future = adapter._pending[task_id][1]
        notify = future.set_result
        monkeypatch.setattr(future, "set_result", lambda outcome: deferred.append((notify, outcome)))
        monkeypatch.setattr(future, "result", reject_wait)
        cancellations.append(adapter._rpc_tasks_cancel(1, {"id": task_id}, agent, peer="peer")["result"])
        return handoff(task_id, attempt_id)

    monkeypatch.setattr(adapter.tasks, "handoff_forward", cancel_before_handoff)
    monkeypatch.setattr(adapter, "_forward_to_profile", reject_transport)
    try:
        sent = adapter._rpc_message_send(1, params(returnImmediately=True), "peer", agent)["result"]
        assert deferred and sent == cancellations[0]
        assert sent["status"]["state"] == protocol.STATE_CANCELED
        assert not adapter._pending and not adapter._owned_tasks
    finally:
        for notify, outcome in deferred:
            notify(outcome)
        asyncio.run(adapter.disconnect())


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_cancel_after_forward_handoff_preserves_local_outcome(adapter, monkeypatch, mode):
    agent = {"slug": "dev", "tenant": "dev", "profile": "dev", "local": False}
    canceled = []
    at_handoff = []

    def forward(*args, **kwargs):
        task_id = next(iter(adapter._owned_tasks))
        at_handoff.append(adapter._rpc_tasks_get(1, {"id": task_id}, agent, peer="peer")["result"]["status"]["state"])
        canceled.append(adapter._rpc_tasks_cancel(1, {"id": task_id}, agent, peer="peer")["result"])
        return "late destination result", protocol.STATE_COMPLETED

    async def forward_async(*args, **kwargs):
        return forward(*args, **kwargs)

    monkeypatch.setattr(adapter, "_forward_to_profile", forward)
    monkeypatch.setattr(adapter, "_forward_to_profile_async", forward_async)

    async def run():
        if mode == "async":
            assert await adapter.connect()
        try:
            result = await asyncio.to_thread(adapter._rpc_message_send, 1, params(), "peer", agent)
            assert at_handoff == [protocol.STATE_WORKING]
            assert canceled and result["result"] == canceled[0]
            assert adapter._rpc_tasks_get(1, {"id": canceled[0]["id"]}, agent, peer="peer")["result"] == canceled[0]
            assert await asyncio.to_thread(wait_until, lambda: not adapter._pending and not adapter._owned_tasks, timeout=5)
        finally:
            await adapter.disconnect()

    asyncio.run(run())


def test_retention_follows_completion_not_creation():
    store = protocol.TaskStore()
    store.create("old-running", "c", "peer")
    for i in range(500):
        store.create(str(i), "c", "peer")
        store.complete(str(i), protocol.STATE_COMPLETED, str(i))
    store.complete("old-running", protocol.STATE_COMPLETED, "late result")
    assert store.get("old-running")["reply"] == "late result"
    assert store.get("0") is None
    assert store.list(page_size=100, with_total=True)[2] == 500


def test_blocking_response_owns_result_after_retention_churn(adapter, monkeypatch):
    clock = ["created"]
    monkeypatch.setattr(protocol, "now_iso", lambda: clock[0])
    adapter.tasks.create("t", "c", "peer")
    future = adapter._add_pending("t", "c")
    pending = {"task_id": "t", "context_id": "c", "future": future, "created_iso": ""}
    monkeypatch.setattr(adapter, "_prepare_task", lambda *a, **kw: (None, pending))

    def observe(*args):
        clock[0] = "settled"
        adapter._resolve_task("t", protocol.STATE_COMPLETED, "owned result")
        committed = adapter._rpc_tasks_get(1, {"id": "t"}, peer="peer")["result"]
        clock[0] = "rendered"
        evict_outcome(adapter.tasks)
        assert adapter.tasks.get("t") is None
        assert committed["status"]["timestamp"] == "settled"
        return future.result(timeout=0)

    monkeypatch.setattr(adapter, "_await_reply", observe)
    try:
        result = adapter._rpc_message_send(1, params(), "peer")["result"]
        assert protocol.extract_text(result["artifacts"][0]) == "owned result"
        assert result["status"]["timestamp"] == "settled"
    finally:
        asyncio.run(adapter.disconnect())


@pytest.mark.parametrize("reconnect", [False, True])
def test_shutdown_closes_admission_before_pending_registration(adapter, monkeypatch, reconnect):
    entered, release = threading.Event(), threading.Event()
    original = adapter._register_inline_push

    def gate(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(adapter, "_register_inline_push", gate)

    async def run():
        seen = []

        async def handle(event: MessageEvent):
            seen.append(event.message_id)

        adapter.set_message_handler(handle)
        assert await adapter.connect()
        waiting = asyncio.create_task(asyncio.to_thread(adapter._rpc_message_send, 1,
                                      params(returnImmediately=True), "peer"))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await adapter.disconnect()
            if reconnect:
                assert await adapter.connect()
            release.set()
            result = await asyncio.wait_for(waiting, 5)
            assert result["result"]["status"]["state"] == protocol.STATE_FAILED
            assert not adapter._pending
            assert not seen
        finally:
            release.set()
            await waiting
            await adapter.disconnect()

    asyncio.run(run())


@pytest.mark.parametrize("cancel_index", [None, 0, 1])
def test_three_same_context_requests_execute_individually(adapter, cancel_index):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        seen = []

        async def handle(event: MessageEvent):
            seen.append(event.message_id)
            entered.set()
            await release.wait()
            if cancel_index == 0:
                await adapter.send(event.source.chat_id, event.message_id, metadata={"notify": True})
                return None
            return event.message_id

        adapter.set_message_handler(handle)
        assert await adapter.connect()
        ids = []
        try:
            for _ in range(3):
                arguments = params(returnImmediately=True)
                arguments["message"]["contextId"] = "same"
                result = await asyncio.to_thread(adapter._rpc_message_send, 1, arguments, "peer")
                ids.append(result["result"]["id"])
            await asyncio.wait_for(entered.wait(), 5)
            watchers = {tid: adapter.tasks.watch(tid) for tid in ids}
            assert all(future is not None for future in watchers.values())
            outcomes = {tid: asyncio.wrap_future(future) for tid, future in watchers.items()}
            if cancel_index is not None:
                adapter._rpc_tasks_cancel(1, {"id": ids[cancel_index]}, peer="peer")
            release.set()
            _, pending = await asyncio.wait(outcomes.values(), timeout=10)
            if pending:
                pytest.fail(f"timed out; seen={seen!r}; pending="
                            f"{[tid for tid, future in outcomes.items() if future in pending]!r}")
            assert seen == ([ids[0], ids[2]] if cancel_index == 1 else ids)
            assert {tid: future.result() for tid, future in outcomes.items()} == {
                tid: (protocol.STATE_CANCELED, "") if i == cancel_index
                else (protocol.STATE_COMPLETED, tid)
                for i, tid in enumerate(ids)
            }
        finally:
            release.set()
            await adapter.cancel_background_tasks()
            await adapter.disconnect()

    asyncio.run(run())


def test_watch_snapshot_remains_coherent_after_interruption_and_cancel():
    store = protocol.TaskStore()
    store.create("t", "c", "peer")
    store.complete("t", protocol.STATE_INPUT_REQUIRED, "Question?")
    observation = store.watch_snapshot("t")
    assert observation is not None
    snapshot, future = observation
    store.complete("t", protocol.STATE_CANCELED)
    assert snapshot["state"] == protocol.STATE_INPUT_REQUIRED
    assert future.result() == (snapshot["state"], snapshot["reply"])


def test_slow_push_does_not_drop_local_records_on_shutdown(adapter, monkeypatch):
    from hermes_constants import get_hermes_home
    entered, release = threading.Event(), threading.Event()

    def slow_push(*args):
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(adapter, "_send_push_notification", slow_push)
    try:
        for i in range(140):
            tid = str(i)
            adapter.tasks.create(tid, "records", "peer")
            adapter.tasks.set_push_config(tid, "http://localhost/hook", protocol.TaskScope("", "", ""))
            adapter._resolve_task(tid, protocol.STATE_COMPLETED, tid)
        assert entered.wait(5)
        assert wait_until(lambda: len(protocol.load_conversation("records", limit=0)) == 140, timeout=5)
        assert not release.is_set()
    finally:
        release.set()
        asyncio.run(adapter.disconnect())
    records = protocol.load_conversation("records", limit=0)
    assert {r["task_id"] for r in records} == {str(i) for i in range(140)}
    audit = [json.loads(line) for line in (get_hermes_home() / "a2a_audit.jsonl").read_text().splitlines()]
    assert {r["task_id"] for r in audit if r["direction"] == "outbound"} == {str(i) for i in range(140)}


def test_subscription_uses_atomic_snapshot_during_cancel_and_eviction(adapter, monkeypatch):
    adapter.tasks.create("t", "c", "peer")
    adapter._resolve_task("t", protocol.STATE_INPUT_REQUIRED, "Question?")
    original = adapter.tasks.subscribe

    @contextmanager
    def churn(*args):
        with original(*args) as observation:
            adapter._rpc_tasks_cancel(1, {"id": "t"}, peer="peer")
            for i in range(501):
                adapter.tasks.create(str(i), "c", "peer")
                adapter.tasks.complete(str(i), protocol.STATE_COMPLETED, str(i))
            yield observation

    monkeypatch.setattr(adapter.tasks, "subscribe", churn)
    output = io.BytesIO()
    handler = SimpleNamespace(wfile=output, send_response=lambda *a: None,
                              send_header=lambda *a: None, end_headers=lambda: None,
                              connection=SimpleNamespace(settimeout=lambda _: None))
    try:
        adapter._rpc_tasks_subscribe(handler, 1, {"id": "t"}, peer="peer")
        frames = [json.loads(line[6:])["result"] for line in output.getvalue().decode().splitlines()
                  if line.startswith("data: ")]
        assert frames[0]["task"]["status"]["state"] == protocol.STATE_INPUT_REQUIRED
        assert frames[1]["statusUpdate"]["status"]["state"] == protocol.STATE_INPUT_REQUIRED
        assert not adapter.tasks._watchers
    finally:
        asyncio.run(adapter.disconnect())


def test_recording_capacity_refuses_execution_and_shutdown_drains_accepted_records(adapter):
    async def run():
        async def handle(event: MessageEvent):
            pytest.fail("capacity refusal must not execute")

        adapter.set_message_handler(handle)
        assert await adapter.connect()
        try:
            adapter._completion_io._record_slots = threading.BoundedSemaphore(2)
            for i in range(2):
                tid = str(i)
                adapter.tasks.create(tid, "capacity", "peer")
                assert adapter._add_pending(tid, "capacity") is not None
            result = await asyncio.to_thread(adapter._rpc_message_send, 1, params(), "peer")
            task = result["result"]
            assert task["status"]["state"] == protocol.STATE_FAILED
            assert "capacity" in protocol.extract_text(task["status"]["message"])
        finally:
            await adapter.disconnect()
        records = protocol.load_conversation("capacity", limit=0)
        assert {r["task_id"] for r in records} == {"0", "1"}

    asyncio.run(run())
