"""After a refused suspend the idle watcher waits longer before it asks again.

Refusals in a row wait 1, 2, 4, then 5 minutes, each give or take a tenth. Only an
answered refusal counts: no usable answer (no reply, a busy or failing endpoint) and every other
abandoned attempt keep the flat minute and leave the streak alone, and an accepted suspend or real
inbound ends it.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from gateway.scale_to_zero import REFUSED, next_suspend_wait, suspend_answer
from tests.gateway.test_scale_to_zero_watcher import _runner_with
from tests.waiting import async_wait_until

_SLEEP_URL = "https://sleep.example/instance?t=s"


class _Clock:
    """The wall clock the watcher reads, moved by hand so each wait is read exactly."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _watcher(monkeypatch, lever: str, answers: list):
    """A runner about to suspend by *lever* ("in-guest" or "brokered") whose attempts get *answers* in order."""
    r, adapter = _runner_with(monkeypatch, idle=True, can_self_suspend=lever == "in-guest")
    monkeypatch.setenv("GATEWAY_RELAY_SLEEP_URL", _SLEEP_URL)
    monkeypatch.setattr("gateway.scale_to_zero.FLY_FREEZE_GRACE_S", 0.0)
    for name in ("suspend_self", "request_brokered_suspend"):
        monkeypatch.setattr(f"gateway.scale_to_zero.{name}", lambda *a, **k: answers.pop(0))
    clock = _Clock()
    monkeypatch.setattr(time, "time", clock)
    return r, adapter, clock


async def _wait_after(r, clock, attempt=None) -> float:
    """Let the last wait run out, make one more attempt, and return the wait it leaves behind."""
    clock.now = max(clock.now, r._scale_to_zero_cooldown_until)
    await (attempt or r._scale_to_zero_self_suspend)()
    return r._scale_to_zero_cooldown_until - clock.now


def _minutes(wait: float) -> int | None:
    """The step of the schedule a jittered wait stands for, or None when it is outside every step."""
    return next((m for m in (1, 2, 4, 5) if abs(wait - m * 60) <= m * 6 + 1e-6), None)


@pytest.mark.asyncio
@pytest.mark.parametrize("lever", ["in-guest", "brokered"])
async def test_each_refusal_in_a_row_waits_longer_up_to_five_minutes(monkeypatch, lever):
    r, _, clock = _watcher(monkeypatch, lever, [REFUSED] * 5)

    waits = [await _wait_after(r, clock) for _ in range(5)]

    assert [_minutes(wait) for wait in waits] == [1, 2, 4, 5, 5]


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["accepted-suspend", "real-inbound"])
async def test_an_accepted_suspend_or_real_inbound_ends_the_streak(monkeypatch, ended_by):
    answers = [REFUSED, REFUSED, True, REFUSED]
    r, _, clock = _watcher(monkeypatch, "brokered", answers)
    await _wait_after(r, clock)
    await _wait_after(r, clock)

    if ended_by == "accepted-suspend":
        await _wait_after(r, clock)
    else:
        answers.remove(True)
        r._scale_to_zero_note_real_inbound()

    assert _minutes(await _wait_after(r, clock)) == 1


def _no_usable_answer(monkeypatch, r, adapter, answers):
    answers.append(False)
    return r._scale_to_zero_self_suspend


def _no_lever(monkeypatch, r, adapter, answers):
    monkeypatch.delenv("GATEWAY_RELAY_SLEEP_URL")
    return r._scale_to_zero_self_suspend


async def _watcher_gives_one_attempt_up(r) -> None:
    task = asyncio.create_task(r._scale_to_zero_watcher(interval=0.01))
    try:
        await async_wait_until(
            lambda: r._scale_to_zero_cooldown_until > time.time(), what="the watcher to abandon an attempt"
        )
    finally:
        r._running = False
        await asyncio.wait_for(task, timeout=5)


def _through_the_watcher(spoil):
    """An attempt the watcher itself gives up before it reaches a lever, spoiled by *spoil*."""

    def arrange(monkeypatch, r, adapter, answers):
        spoil(monkeypatch, r, adapter)
        return lambda: _watcher_gives_one_attempt_up(r)

    return arrange


def _busy_mid_quiesce(monkeypatch, r, adapter):
    readings = iter([True])
    monkeypatch.setattr(r, "_scale_to_zero_is_idle", lambda: next(readings, False))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_no_usable_answer, id="no-usable-answer"),
        pytest.param(_no_lever, id="no-lever"),
        pytest.param(_through_the_watcher(lambda mp, r, a: mp.setattr(a, "hold_redial", lambda: False)), id="relay-hold-refused"),
        pytest.param(_through_the_watcher(lambda mp, r, a: mp.setattr(a, "ack", False)), id="quiesce-not-acked"),
        pytest.param(_through_the_watcher(_busy_mid_quiesce), id="no-longer-idle-after-quiesce"),
    ],
)
async def test_an_attempt_that_was_not_refused_waits_a_minute_and_keeps_the_streak(monkeypatch, arrange):
    answers = [REFUSED, REFUSED]
    r, adapter, clock = _watcher(monkeypatch, "brokered", answers)
    await _wait_after(r, clock)
    await _wait_after(r, clock)

    with monkeypatch.context() as spoiled:
        attempt = arrange(spoiled, r, adapter, answers)
        assert await _wait_after(r, clock, attempt) == pytest.approx(60.0)

    answers.append(REFUSED)
    assert _minutes(await _wait_after(r, clock)) == 4


@pytest.mark.parametrize(
    "status,answer",
    [(204, True), (409, REFUSED), (403, REFUSED), (408, False), (429, False), (503, False), (500, False), (0, False)],
)
def test_only_a_plain_no_from_the_endpoint_is_a_refusal(status, answer):
    """Busy (408, 429, 503), failing (any other 5xx) and unreadable replies are no usable answer."""
    assert suspend_answer(status) is answer


def test_the_wait_after_a_refusal_is_jittered_by_a_tenth_either_way():
    waits = [next_suspend_wait(0, REFUSED)[1] for _ in range(50)]

    assert min(waits) < 60.0 < max(waits)
    assert all(54.0 <= wait <= 66.0 for wait in waits)
