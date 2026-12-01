"""Republish the persisted in-flight count when a post-reply review starts or ends.

A review runs on its own thread after the reply is delivered, so the turn-boundary writes of
``_persist_active_agents`` neither see it start nor see it end: a count written while it ran would
stay high until the next turn. The review thread only schedules the write; the count itself is
recomputed on the gateway loop, which owns the session state it reads.
"""

from __future__ import annotations

import asyncio

from agent.background_review import set_background_review_listener


def install_review_count_publisher(runner, loop: asyncio.AbstractEventLoop) -> None:
    def _publish() -> None:
        try:
            loop.call_soon_threadsafe(runner._persist_active_agents)
        except RuntimeError:
            pass  # the loop is closed: the gateway is stopping

    set_background_review_listener(_publish)
