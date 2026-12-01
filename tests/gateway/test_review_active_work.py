"""A post-reply memory/skill review is in-flight work for status, drain and the restart wait.

It runs on its own thread after the reply is delivered, so it is in no turn bookkeeping: before the
review registry existed the gateway reported idle (and a restart proceeded) while a review could
still write memory or a skill.
"""
import asyncio
from threading import Lock
from types import SimpleNamespace

import pytest

from agent.background_review import (
    finish_background_review_run,
    prepare_background_review_run,
)
from tests.gateway.restart_test_helpers import make_restart_runner


def _idle_runner():
    runner, _adapter = make_restart_runner()
    runner._running_agents = {}
    return runner


def _start_review():
    agent = SimpleNamespace(_background_review_run=None, _background_review_lock=Lock())
    run = prepare_background_review_run(agent)
    assert run is not None
    return agent, run


def test_idle_gateway_with_a_live_review_is_busy_until_it_finishes():
    runner = _idle_runner()
    assert runner._active_work_count() == 0
    assert runner._awaitable_work_count() == 0
    assert runner._describe_active_work() == []

    agent, run = _start_review()
    try:
        assert runner._active_work_count() == 1
        assert runner._awaitable_work_count() == 1
        assert runner._drain_work_counts()[-1] == 1
        assert [u["kind"] for u in runner._describe_active_work()] == ["review"]
    finally:
        finish_background_review_run(agent, run)

    assert runner._active_work_count() == 0
    assert runner._awaitable_work_count() == 0
    assert runner._drain_work_counts() == (0, 0, 0, 0, 0)
    assert runner._describe_active_work() == []


@pytest.mark.asyncio
async def test_drain_waits_for_a_live_review():
    runner = _idle_runner()
    agent, run = _start_review()
    drain = asyncio.create_task(runner._drain_active_agents(5.0, 5.0))
    try:
        await asyncio.sleep(0.2)
        assert not drain.done(), "drain passed while a review could still write a skill"
    finally:
        finish_background_review_run(agent, run)
    snapshot, timed_out = await asyncio.wait_for(drain, timeout=5.0)
    assert snapshot == {}
    assert timed_out is False
