"""A reset must invalidate stale snapshots taken before probe configuration loads."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest

from agent import chat_completion_stale_breaker as breaker


@pytest.mark.parametrize("allow_probe", [True, False])
def test_reset_during_probe_config_read_does_not_reject_healthy_state(monkeypatch, allow_probe):
    agent = SimpleNamespace(_consecutive_stale_streams=3, _stale_probe_after=1000.0)
    config_started = threading.Event()
    resume_check = threading.Event()
    monkeypatch.setattr(breaker, "stale_giveup", lambda: 3)
    monkeypatch.setattr(breaker.time, "monotonic", lambda: 100.0)

    def interval():
        config_started.set()
        assert resume_check.wait(timeout=5), "probe config read was not released"
        return 300.0

    monkeypatch.setattr(breaker, "_stale_probe_interval", interval)
    with ThreadPoolExecutor(max_workers=1) as pool:
        check = pool.submit(breaker._check_stale_giveup, agent, allow_probe=allow_probe)
        try:
            assert config_started.wait(timeout=5), "check did not reach config read"
            breaker._reset_stale_streak(agent)
        finally:
            resume_check.set()
        check.result(timeout=5)

    assert agent._consecutive_stale_streams == 0
    assert agent._stale_probe_after == 0.0


def test_concurrent_stale_increments_keep_every_attempt(monkeypatch):
    # Announce lock contention before acquisition so no timing/sleep decides
    # whether the second increment races the first read-modify-write.
    attempted = threading.Event()
    read_started = threading.Event()
    state_lock = threading.RLock()
    first_reader = []

    class AnnouncingLock:
        def __enter__(self):
            if first_reader and threading.get_ident() != first_reader[0]:
                attempted.set()
            state_lock.acquire()

        def __exit__(self, *_args):
            state_lock.release()

    monkeypatch.setattr(breaker, "_stale_state_lock", AnnouncingLock(), raising=False)

    class SlowStreak:
        def __init__(self):
            self.value = 0

        @property
        def _consecutive_stale_streams(self):
            snapshot = self.value
            if not first_reader:
                first_reader.append(threading.get_ident())
                read_started.set()
                assert attempted.wait(timeout=5)
            return snapshot

        @_consecutive_stale_streams.setter
        def _consecutive_stale_streams(self, value):
            self.value = value
            if threading.get_ident() != first_reader[0]:
                attempted.set()

    agent = SlowStreak()

    def contender():
        assert read_started.wait(timeout=5)
        breaker._bump_stale_streak(agent)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(breaker._bump_stale_streak, agent)
        second = pool.submit(contender)
        first.result(timeout=5)
        second.result(timeout=5)
    assert agent.value == 2
