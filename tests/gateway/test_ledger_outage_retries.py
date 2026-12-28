"""A reply that could not reach its platform is retried, further and further apart, until the platform is back."""

import itertools

import httpx
import pytest

from gateway import delivery_ledger
from gateway.config import Platform
from gateway.platforms import helpers
from gateway.platforms.base import SendResult
from gateway.platforms.base_delivery_ledger import redeliver_row
from gateway.platforms.helpers import failed_send
from gateway.run import GatewayRunner

HOUR = 3600


class _Adapter:
    """Every send fails with ``failure`` until ``back_at`` on the simulated clock."""

    def __init__(self, clock, failure, back_at):
        self.clock, self.failure, self.back_at = clock, failure, back_at
        self.platform, self.attempts, self.delivered = Platform.SIGNAL, [], []

    async def send(self, chat_id, content, metadata=None):
        self.attempts.append(self.clock[0])
        if self.clock[0] < self.back_at:
            return failed_send(self.failure)
        self.delivered.append(content)
        return SendResult(success=True)


@pytest.fixture
def clock(monkeypatch):
    now = [delivery_ledger.time.time()]
    monkeypatch.setattr(delivery_ledger.time, "time", lambda: now[0])
    return now


async def _run_out_the_timer(clock, failure, back_after):
    """Record a failed reply, then redeliver at every deadline the ledger hands the runner's timer."""
    start = clock[0]
    adapter = _Adapter(clock, failure, start + back_after)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.adapters, runner._profile_adapters, runner._running = {Platform.SIGNAL: adapter}, {}, False

    async def keep_all(claimed, require_success=False):
        return list(claimed)
    runner._clear_resume_pending_for_claimed_obligations = keep_all
    delivery_ledger.record_obligation(obligation_id="o", session_key="s", platform="signal", chat_id="+1555",
                                      thread_id=None, content="the answer")
    delivery_ledger.mark_failed("o", str(failure))
    while waiting := delivery_ledger.pending_retries():
        clock[0] = max(clock[0], waiting[0]["not_before"]) + 1
        await runner._redeliver_failed_obligations_for_platform(Platform.SIGNAL)
        assert len(adapter.attempts) < 100
    return adapter, [at - start for at in adapter.attempts]


@pytest.mark.asyncio
async def test_reply_arrives_once_a_long_outage_ends(clock):
    adapter, _ = await _run_out_the_timer(clock, httpx.ConnectError("connection refused"), 6 * HOUR)

    assert [text.endswith("the answer") for text in adapter.delivered] == [True]
    assert clock[0] - adapter.back_at <= HOUR + 1


@pytest.mark.asyncio
async def test_retries_spread_out_and_end_with_the_ledgers_expiry(clock):
    _, at = await _run_out_the_timer(clock, httpx.ConnectError("connection refused"), 1000 * HOUR)

    assert len(at) < 50 and max(later - earlier for earlier, later in itertools.pairwise(at)) <= HOUR + 1
    assert 23 * HOUR < at[-1] < 25 * HOUR


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ReadTimeout("timed out"), httpx.ReadError("reset"), *(httpx.HTTPStatusError(
    "answered", request=httpx.Request("POST", "http://x"), response=httpx.Response(code)) for code in (400, 429, 500, 503))])
async def test_uncertain_or_answered_reply_keeps_the_attempts_budget(clock, failure):
    adapter, at = await _run_out_the_timer(clock, failure, 6 * HOUR)

    assert len(at) == delivery_ledger.MAX_ATTEMPTS - 1 and not adapter.delivered


@pytest.mark.asyncio
async def test_an_attempt_that_showed_a_part_again_is_not_free(monkeypatch):
    """The whole reply is sent when nothing remembers which parts arrived (a rebuilt adapter): repeating its start
    every hour for a day would flood the chat. Once the rest is remembered, retrying only that is free."""
    monkeypatch.setattr(helpers, "_PART_RETRY_DELAYS", ())

    class Split:
        async def send(self, chat_id, content, metadata=None):
            async def one(part):
                return SendResult(success=True) if part == "head" else failed_send(httpx.ConnectError("refused"))
            return await helpers.send_chunks(["head", "rest"], one)
    adapter, row = Split(), {"obligation_id": "split", "chat_id": "1", "content": "head rest"}

    assert not delivery_ledger.unsent_in_outage(await redeliver_row(row, adapter, None, ""))
    assert delivery_ledger.unsent_in_outage(await redeliver_row(row, adapter, None, ""))
