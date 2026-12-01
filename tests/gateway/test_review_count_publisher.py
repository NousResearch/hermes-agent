"""The persisted in-flight count is republished, on the gateway loop, when a post-reply review starts or ends."""
import asyncio
from threading import Lock
from types import SimpleNamespace

import pytest

from agent.background_review import (
    finish_background_review_run,
    prepare_background_review_run,
    set_background_review_listener,
)
from gateway.review_work_sync import install_review_count_publisher


def _start_review():
    agent = SimpleNamespace(_background_review_run=None, _background_review_lock=Lock())
    run = prepare_background_review_run(agent)
    assert run is not None
    return agent, run


@pytest.mark.asyncio
async def test_review_start_and_end_republish_the_persisted_count_on_the_loop():
    published = []

    class _Runner:
        def _persist_active_agents(self):
            published.append(asyncio.get_running_loop())

    runner = _Runner()
    install_review_count_publisher(runner, asyncio.get_running_loop())
    try:
        agent, run = await asyncio.to_thread(_start_review)  # a review thread, not the loop thread
        await asyncio.sleep(0.05)
        assert len(published) == 1
        await asyncio.to_thread(finish_background_review_run, agent, run)
        await asyncio.sleep(0.05)
        assert len(published) == 2
        assert all(loop is asyncio.get_running_loop() for loop in published)
    finally:
        set_background_review_listener(None)
