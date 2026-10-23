"""A full disk must not turn settlement/claim recovery into a tight retry loop or a log storm.

Every write fails until space is freed, which can last minutes. The retries therefore double their
wait (2 s, then 4, 8, ... 30 s) and log the condition once per outage; each later attempt is a
DEBUG line. Recovery itself is unchanged: the first attempt that succeeds settles the turn.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from gateway import session_authority, session_settlement_recovery as recovery
from persistence.core.errors import DiskFull

LOGGER = "gateway.session_settlement_recovery"


class _SleepingLoop:
    """Stands in for the ``asyncio`` module: records sleeps, awaits coroutines directly, and
    raises the queued storage failures in ``to_thread`` order."""

    def __init__(self, failures=()):
        self.sleeps = []
        self.failures = list(failures)

    async def sleep(self, seconds):
        self.sleeps.append(seconds)

    async def shield(self, awaitable):
        return await awaitable

    async def to_thread(self, function, *args, **kwargs):
        if self.failures:
            raise self.failures.pop(0)
        return function(*args, **kwargs)


@pytest.mark.asyncio
async def test_recover_failed_settlement_backs_off_to_the_cap_and_warns_once(monkeypatch, caplog):
    loop = _SleepingLoop(DiskFull("database or disk is full") for _ in range(5))
    monkeypatch.setattr(recovery, "asyncio", loop)
    monkeypatch.setattr(recovery, "_mark_unknown", lambda authority, row: "stamped")
    monkeypatch.setattr("gateway.session_runtime_workers.track_mutation",
                        lambda authority, operation: operation)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert await recovery.recover_failed_settlement(object(), {"admission_id": "a-1"}) == "stamped"

    assert loop.sleeps == [2.0, 4.0, 8.0, 16.0, 30.0], "the disk-full wait must double up to its cap"
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1, [record.getMessage() for record in warnings]
    assert "disk is full" in warnings[0].getMessage()
    assert sum(record.levelno == logging.DEBUG for record in caplog.records) == 4


@pytest.mark.asyncio
async def test_claim_retry_backs_off_on_a_full_disk_and_warns_once(monkeypatch, caplog):
    class _ClaimingAuthority:
        def __init__(self, failures):
            self.failures = failures

        async def _claim_next(self, ref, live):
            if self.failures:
                raise self.failures.pop(0)
            return {"admission_id": "a-1", "status": "queued"}, True

        def _drain_stopping(self, ref, live):
            return False

    loop = _SleepingLoop()
    monkeypatch.setattr(session_authority, "asyncio", loop)
    owner = _ClaimingAuthority([DiskFull("database or disk is full") for _ in range(5)])

    with caplog.at_level(logging.DEBUG, logger="gateway.session_authority"):
        assert await session_authority.SessionAuthority._claim_with_retry(
            owner, SimpleNamespace(session_id="session-1"), SimpleNamespace(deferred_compress=None),
        ) == ({"admission_id": "a-1", "status": "queued"}, True)

    assert loop.sleeps == [2.0, 4.0, 8.0, 16.0, 30.0]
    outage = [record for record in caplog.records
              if record.levelno == logging.WARNING and "cannot start a turn" in record.getMessage()]
    assert len(outage) == 1
    assert sum(record.levelno == logging.DEBUG for record in caplog.records) == 4
