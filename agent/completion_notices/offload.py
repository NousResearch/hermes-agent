"""Building a background command's completion notice beside the event loop."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


async def built_with_siblings(builds: dict[asyncio.Future, Any], chat: Any, build: Callable[..., dict], *args: Any) -> dict:
    """``build(*args)`` on a worker: masking 200,000 characters on the loop stalls every chat for 0.2 s.

    It returns once the builds of the same *chat* that were running beside it are done too, so results that were
    ready together reach the batch window together and wake the agent once. *builds* holds the running ones."""
    task = asyncio.ensure_future(asyncio.to_thread(build, *args))
    builds[task] = chat
    task.add_done_callback(builds.pop)
    event = await task
    if siblings := [other for other, owner in builds.items() if owner == chat]:
        await asyncio.wait(siblings)
    return event
