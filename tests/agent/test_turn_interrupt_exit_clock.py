"""The shared retry wait lasts as long as it was asked to, whatever happens to the wall clock."""

from datetime import timedelta
from unittest.mock import patch

import pytest

from agent import turn_interrupt_exit, turn_retry_receipt
from tests.agent import test_run_agent as _base

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

_SLICE = turn_interrupt_exit._SLEEP_SLICE_S


class _Host:
    """A machine whose wall clock can be stepped and which can be suspended, driven by the wait's own slices."""

    def __init__(self, fake_clock, monkeypatch):
        self._clock = fake_clock
        self._suspended = 0.0
        self._events = []
        self._start = fake_clock.monotonic_now
        fake_clock.freeze("2026-01-01T00:00:00+00:00")
        proxy = fake_clock.install(turn_interrupt_exit)
        advance = proxy.sleep

        def sleep(seconds):
            advance(seconds)
            while self._events and self.awake >= self._events[0][0]:
                self._events.pop(0)[1]()

        proxy.sleep = sleep
        monkeypatch.setattr("hermes_time.deadline_clock", lambda: fake_clock.monotonic_now + self._suspended)

    @property
    def awake(self):
        return self._clock.monotonic_now - self._start

    @property
    def elapsed(self):
        return self.awake + self._suspended

    @property
    def slices(self):
        return len(self._clock.sleep_calls)

    def at(self, awake_s, event):
        self._events.append((awake_s, event))

    def step_wall(self, seconds):
        self._clock.wall_now += timedelta(seconds=seconds)

    def suspend(self, seconds):
        self.step_wall(seconds)
        self._suspended += seconds


@pytest.fixture
def host(fake_clock, monkeypatch):
    return _Host(fake_clock, monkeypatch)


def _wait(agent, seconds):
    """Run the wait inside a turn: (its return value, its receipt, the activity labels it touched)."""
    labels = []
    with (
        turn_retry_receipt.turn_scope(agent),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_touch_activity", labels.append),
    ):
        stopped = turn_interrupt_exit.interruptible_backoff_sleep(
            agent, seconds, None, messages=[{"role": "user", "content": "hi"}], conversation_history=[],
            api_call_count=1, abort_message="stop", interrupt_text="Operation interrupted.",
            activity_label="retry backoff",
        )
        result = {"completed": True} if stopped is None else stopped
        turn_retry_receipt.export(agent, result)
    (receipt,) = result["retry_receipts"]
    return stopped, receipt, labels


@pytest.mark.parametrize("step_s", [3600, -3600], ids=["forward", "backward"])
def test_wall_clock_step_does_not_change_the_wait(agent, host, step_s):
    host.at(5, lambda: host.step_wall(step_s))
    stopped, receipt, labels = _wait(agent, 60.0)

    assert stopped is None
    assert 60 - _SLICE <= host.elapsed <= 60 + 2 * _SLICE
    assert receipt["waited_s"] == pytest.approx(host.elapsed, abs=0.1)
    assert labels[0] in {"retry backoff, 29s remaining", "retry backoff, 30s remaining"}


def test_stop_after_a_backward_step_reports_the_time_really_waited(agent, host):
    host.at(5, lambda: host.step_wall(-600))
    host.at(30, lambda: setattr(agent, "_interrupt_requested", True))
    stopped, receipt, _labels = _wait(agent, 60.0)

    assert stopped["interrupted"] is True
    assert host.elapsed == pytest.approx(30, abs=2 * _SLICE)
    assert receipt["resolution"] == "stopped"
    assert receipt["waited_s"] == pytest.approx(host.elapsed, abs=0.1)


def test_wait_that_ran_out_during_suspend_ends_on_wake(agent, host):
    host.at(5, lambda: host.suspend(3600))
    stopped, receipt, _labels = _wait(agent, 60.0)

    assert stopped is None
    assert host.awake == pytest.approx(5, abs=2 * _SLICE)
    assert receipt["waited_s"] == pytest.approx(host.elapsed, abs=0.1)


def test_activity_label_never_counts_below_zero(agent, host):
    # The touch follows the 150th slice, so the machine wakes there with the wait long over.
    host.at(30 - _SLICE / 2, lambda: host.suspend(3600))
    _stopped, _receipt, labels = _wait(agent, 60.0)

    assert labels == ["retry backoff, 0s remaining"]


def test_zero_wait_honours_a_pending_stop_without_sleeping(agent, host):
    agent._interrupt_requested = True
    stopped, receipt, _labels = _wait(agent, 0)

    assert stopped["interrupted"] is True
    assert (receipt["resolution"], receipt["waited_s"], host.slices) == ("stopped", 0.0, 0)
