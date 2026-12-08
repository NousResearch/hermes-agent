"""``gateway.restart_window``: opt-in hold for the chat ``/restart`` before it starts draining.

Absent (the default) the key must change nothing — the restart still happens at the first idle
moment. Present, a /restart outside the window serves normally until it opens; a forced restart
(``/restart --force``, ``{"force": true}``, a service restart) never waits.
"""
from datetime import datetime, timedelta

import pytest

from tests.gateway.restart_test_helpers import make_restart_runner


def test_a_window_is_parsed_as_minutes_after_midnight():
    from gateway.restart_window import parse_window

    assert parse_window("03:00-06:00") == (180, 360)
    assert parse_window(" 23:30 - 02:15 ") == (1410, 135)
    assert parse_window("3:05-4:00") == (185, 240)


@pytest.mark.parametrize("raw", [None, "", "nonsense", "03:00", "24:00-06:00", "03:00-61:00", "04:00-04:00"])
def test_an_unusable_window_means_no_window(raw):
    """A typo must fall back to today's behaviour, never to a permanent hold."""
    from gateway.restart_window import parse_window

    assert parse_window(raw) is None


def test_windows_may_wrap_midnight():
    from gateway.restart_window import in_window

    assert in_window((180, 360), 4 * 60)          # 04:00 inside 03:00-06:00
    assert not in_window((180, 360), 6 * 60)      # end is exclusive
    assert in_window((23 * 60, 2 * 60), 23 * 60 + 30)
    assert in_window((23 * 60, 2 * 60), 60)
    assert not in_window((23 * 60, 2 * 60), 12 * 60)


def test_seconds_until_window_counts_forward_across_midnight():
    from gateway.restart_window import seconds_until_window

    now = datetime(2026, 12, 8, 1, 0)
    assert seconds_until_window((180, 360), now) == pytest.approx(2 * 3600)
    assert seconds_until_window((180, 360), datetime(2026, 12, 8, 4, 0)) == 0.0
    # 23:00-02:00, asked at 10:00 → 13 hours.
    assert seconds_until_window((23 * 60, 2 * 60), datetime(2026, 12, 8, 10, 0)) == pytest.approx(13 * 3600)


def _pin_config(monkeypatch, window, tz="Asia/Seoul"):
    from gateway import restart_window as rw

    monkeypatch.setattr(rw, "window_from_config", lambda: window)
    monkeypatch.setattr(rw, "window_tz", lambda: tz)
    monkeypatch.setattr(rw, "POLL_S", 0.01)
    return rw


class _Runner:
    _restart_force_event = None


@pytest.mark.asyncio
async def test_no_configured_window_returns_at_once(monkeypatch):
    rw = _pin_config(monkeypatch, None)
    assert await rw.await_window(_Runner()) is True


@pytest.mark.asyncio
async def test_an_open_window_returns_at_once(monkeypatch):
    rw = _pin_config(monkeypatch, (0, 24 * 60 - 1))
    assert await rw.await_window(_Runner()) is True


@pytest.mark.asyncio
async def test_a_closed_window_holds_until_it_opens(monkeypatch):
    """The hold polls the clock and proceeds the moment the window opens — no force needed."""
    rw = _pin_config(monkeypatch, (180, 360))
    waits = iter([0.02, 0.0])

    def _until(window, now):
        return next(waits, 0.0)

    monkeypatch.setattr(rw, "seconds_until_window", _until)
    assert await rw.await_window(_Runner()) is True


@pytest.mark.asyncio
async def test_a_force_while_held_restarts_now(monkeypatch):
    import asyncio

    rw = _pin_config(monkeypatch, (180, 360))
    monkeypatch.setattr(rw, "seconds_until_window", lambda window, now: 3600.0)

    class _Forced(_Runner):
        _restart_force_event = asyncio.Event()

    runner = _Forced()
    task = asyncio.ensure_future(rw.await_window(runner))
    await asyncio.sleep(0)  # yield so the task is parked on the force event before it is set
    runner._restart_force_event.set()
    assert await asyncio.wait_for(task, 2.0) is False


def test_hold_note_is_none_inside_the_window_and_names_it_outside(monkeypatch):
    from gateway import restart_window as rw

    monkeypatch.setattr(rw, "window_from_config", lambda: (0, 24 * 60 - 1))
    monkeypatch.setattr(rw, "_zone", lambda tz: datetime.now().astimezone().tzinfo)
    assert rw.hold_note() is None

    monkeypatch.setattr(rw, "window_from_config", lambda: (0, 1))
    monkeypatch.setattr(rw, "seconds_until_window", lambda window, now: 60.0)
    note = rw.hold_note()
    assert note is not None and "00:00-00:01" in note and "Asia/Seoul" in note


def test_request_restart_remembers_the_window_opt_in(monkeypatch):
    """Only an opted-in request consults the window (see restart_when_idle)."""
    from gateway import restart_when_idle as rwi

    class _Runner:
        _restart_task_started = False
        _restart_requested = False
        _restart_detached = False
        _restart_via_service = False
        _restart_defer_outside_window = False
        _restart_force_event = None
        _restart_task = None

        def __init__(self):
            self.created = []

        def _create(self, coro):
            self.created.append(coro)
            coro.close()
            return object()

    runner = _Runner()
    monkeypatch.setattr(rwi.asyncio, "create_task", lambda coro: runner._create(coro))
    assert rwi.request_restart(runner, detached=False, via_service=True, defer_outside_window=True) is True
    assert runner._restart_defer_outside_window is True

    other = _Runner()
    monkeypatch.setattr(rwi.asyncio, "create_task", lambda coro: other._create(coro))
    assert rwi.request_restart(other, detached=False, via_service=True) is True
    assert other._restart_defer_outside_window is False


def test_a_service_restart_ignores_the_window():
    """SIGUSR1 / update pause pass via_service=True with no window opt-in: never held."""
    import inspect

    from gateway.restart_when_idle import request_restart

    sig = inspect.signature(request_restart)
    assert sig.parameters["defer_outside_window"].default is False


@pytest.mark.asyncio
async def test_a_force_during_the_window_hold_skips_the_idle_wait_and_stops_now(monkeypatch):
    """A force that cuts the window hold goes straight to the forced stop.

    The hold is the only wait before the idle one: a ``False`` from ``await_window`` must skip
    ``await_idle`` (never wait for an idle verdict first) and take the force-stop branch.
    """
    import asyncio
    from unittest.mock import AsyncMock

    from gateway import restart_when_idle as rwi
    from gateway import restart_window as rw

    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    idle_calls, window_calls = [], []

    async def _window(_runner):
        window_calls.append(1)
        return False  # a force cut the hold

    async def _idle(_runner):
        idle_calls.append(1)
        return True

    monkeypatch.setattr(rw, "await_window", _window)
    monkeypatch.setattr(rwi, "await_idle", _idle)

    assert rwi.request_restart(runner, detached=False, via_service=True, defer_outside_window=True)
    task = runner._restart_task
    assert task is not None
    await asyncio.wait_for(asyncio.shield(task), 2.0)

    assert window_calls == [1], "an opted-in restart consults the window first"
    assert idle_calls == [], "a forced window hold restarts now; no idle verdict is waited for"
    runner.stop.assert_awaited_once()
    assert runner._restart_drain_timeout == 0.0, "a forced restart does not drain"
