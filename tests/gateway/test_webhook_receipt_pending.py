"""A receipt claim is ``pending`` until its delivery is admitted or handed off: a cut-short request or a lost
coalescing buffer never leaves a delivery answered as done with nothing run, and a repeat of a delivery
still in flight is told to retry instead of being answered as a success."""

import asyncio
import json
import threading
from unittest.mock import MagicMock

import pytest

from gateway.platforms.base import SendResult
from gateway.platforms.webhooks.receipts import read_history, receipts_path
from hermes_constants import get_hermes_home
from tests.gateway.test_webhook_coalescing import _capture_admissions, _coalesce_route, _make_adapter, _payload
from tests.gateway.test_webhook_receipts import _gateway, _new_process
from tests.waiting import async_wait_until


def _request(delivery_id, route="alerts", body=b'{"n": 1}'):
    request = MagicMock()
    request.headers = {"X-GitHub-Delivery": delivery_id, "X-GitHub-Event": "push"}
    request.content_length, request.method = len(body), "POST"
    request.match_info = {"route_name": route}

    async def read():
        return body
    request.read = read
    return request


async def _post(adapter, delivery_id, route="alerts", body=b'{"n": 1}'):
    response = await adapter._handle_webhook(_request(delivery_id, route, body))
    return response.status, json.loads(response.text)["status"]


@pytest.mark.asyncio
async def test_a_request_cancelled_while_its_claim_commits_leaves_the_delivery_retryable():
    sent = []
    adapter = _gateway(sent)
    committed, resume = threading.Event(), threading.Event()
    real_claim = adapter._receipts.claim

    def claim_then_stall(*args):  # the claim row commits; the request is gone before it hears back
        row = real_claim(*args)
        committed.set()
        resume.wait(10)
        return row

    adapter._receipts.claim = claim_then_stall
    request = asyncio.ensure_future(adapter._handle_webhook(_request("d-cut")))
    assert await asyncio.to_thread(committed.wait, 10)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    resume.set()
    adapter._receipts.claim = real_claim
    await async_wait_until(lambda: not adapter._receipts._live, timeout=10, what="the stale claim let go")

    # Nothing was sent, so the provider's retry is processed, here and after a restart alike.
    assert await _post(adapter, "d-cut") == (200, "delivered")
    assert sent == ["alert 1"]


@pytest.mark.asyncio
async def test_a_repeat_while_the_first_copy_is_in_flight_is_retryable_until_it_settles():
    sent, results, gate, sending = [], [SendResult(success=False, error="chat not found")], asyncio.Event(), asyncio.Event()
    adapter = _gateway(sent)
    target = adapter.gateway_runner.adapters[next(iter(adapter.gateway_runner.adapters))]

    async def slow_send(chat_id, content, **_kw):
        sending.set()
        await gate.wait()
        sent.append(content)
        return results.pop(0) if results else SendResult(success=True)

    target.send = slow_send
    first = asyncio.ensure_future(_post(adapter, "d-race"))
    await asyncio.wait_for(sending.wait(), 10)
    # The first copy may still fail: a success answer here would make the sender drop the delivery.
    assert await _post(adapter, "d-race") == (503, "in_progress")
    gate.set()
    assert await first == (502, "error")  # the target refused it: nothing landed
    assert await _post(adapter, "d-race") == (200, "delivered")
    assert sent == ["alert 1", "alert 1"]
    history = [(row["outcome"], row["reason"]) for row in read_history(receipts_path(get_hermes_home()))]
    assert ("duplicate", "the first copy is still in flight; the sender was asked to retry") in history


@pytest.mark.asyncio
async def test_a_buffered_batch_lost_with_its_gateway_is_retaken_and_an_ambiguous_handoff_is_not(monkeypatch):
    route = {"pr": _coalesce_route(key="pull_request.number", window_seconds=60)}
    dying = _make_adapter(routes=route)
    _capture_admissions(dying, monkeypatch)
    for delivery in ("b-1", "b-2"):
        assert await _post(dying, delivery, "pr", _payload(7)) == (202, "coalesced")
    # The gateway exits with the batch still buffered: nothing was admitted, so the provider's resend
    # to the next gateway is buffered again instead of answered as a duplicate.
    _new_process(monkeypatch)
    restarted = _make_adapter(routes=route)
    admitted = _capture_admissions(restarted, monkeypatch)
    assert await _post(restarted, "b-1", "pr", _payload(7)) == (202, "coalesced")
    assert await _post(restarted, "b-2", "pr", _payload(7)) == (202, "coalesced")

    # A batch whose admission was invoked and cut short may have taken effect: its superseded
    # delivery is quarantined, never admitted twice.
    admitting = asyncio.Event()

    async def hang(_adapter, _event):
        admitting.set()
        await asyncio.Event().wait()
    monkeypatch.setattr("gateway.platforms.webhook_ingress.admit_producer", hang)
    flushing = asyncio.ensure_future(restarted._coalescer.flush())
    await asyncio.wait_for(admitting.wait(), 10)
    for task in list(restarted._background_tasks):
        task.cancel()
    await asyncio.gather(flushing, return_exceptions=True)
    assert await _post(restarted, "b-1", "pr", _payload(7)) == (200, "quarantined")
    assert admitted == []
    # A gateway start closes what is left: the batch head (pending, the ledger dedupes it) is given back.
    _new_process(monkeypatch)
    assert await asyncio.to_thread(_make_adapter(routes=route)._receipts.recover_abandoned) == 1


@pytest.mark.asyncio
async def test_a_delivery_cut_short_during_its_handoff_still_gets_its_one_attempt():
    """max_delivery_attempts=1: a direct send or a coalesced batch cancelled while its handoff commits
    never invoked its effect, so it made no attempt and the provider's retry still runs."""
    sent = []
    direct = _gateway(sent, max_delivery_attempts=1)
    batched = _make_adapter(routes={"pr": {**_coalesce_route(key="pull_request.number", window_seconds=60),
                                           "max_delivery_attempts": 1}})
    committed, resume = threading.Event(), threading.Event()

    def park_handoff(store):  # the handoff commits; its caller is cancelled before it hears back
        real = store.handoff

        def handoff_then_stall(*args):
            try:
                return real(*args)
            finally:
                committed.set()
                resume.wait(10)
        store.handoff = handoff_then_stall
        return real

    async def cancel_once_committed(task):
        assert await asyncio.to_thread(committed.wait, 10)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        resume.set()

    real = park_handoff(direct._receipts)
    await cancel_once_committed(asyncio.ensure_future(direct._handle_webhook(_request("d-cut"))))
    direct._receipts.handoff = real
    await async_wait_until(lambda: not direct._background_tasks, timeout=10, what="the claim given back")
    assert sent == []
    assert await _post(direct, "d-cut") == (200, "delivered")
    assert sent == ["alert 1"]

    for delivery in ("b-1", "b-2"):
        assert await _post(batched, delivery, "pr", _payload(7)) == (202, "coalesced")
    committed.clear(), resume.clear()
    real = park_handoff(batched._receipts)
    flushing = asyncio.ensure_future(batched._coalescer.flush())
    assert await asyncio.to_thread(committed.wait, 10)
    for task in list(batched._background_tasks):
        task.cancel()
    await asyncio.gather(flushing, return_exceptions=True)
    resume.set()
    batched._receipts.handoff = real
    await async_wait_until(lambda: not batched._background_tasks, timeout=10, what="the batch given back")
    for delivery in ("b-1", "b-2"):
        assert await _post(batched, delivery, "pr", _payload(7)) == (202, "coalesced")
