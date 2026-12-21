"""Deterministic worker contention for gateway routing tests."""
import asyncio
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor


def _park_pool(pool, release, *, count=None, timeout=5):
    """Queue blockers ahead of the operation under test, one per worker by default."""
    for _ in range(pool._max_workers if count is None else count):
        pool.submit(release.wait, timeout)


@contextlib.asynccontextmanager
async def _saturated_default_pool():
    """The running loop's default executor with every worker parked until the block exits. Yields a probe
    ``to_thread`` call queued behind them: still pending at the end of the block proves the pool stayed full."""
    loop = asyncio.get_running_loop()
    default = ThreadPoolExecutor(max_workers=2, thread_name_prefix="default-pool")
    loop.set_default_executor(default)
    release = threading.Event()
    started = [threading.Event() for _ in range(2)]

    def park(event):
        event.set()
        release.wait(30)

    parked = [asyncio.ensure_future(asyncio.to_thread(park, event)) for event in started]
    with ThreadPoolExecutor(max_workers=1) as watcher:
        assert await loop.run_in_executor(watcher, lambda: all(event.wait(10) for event in started))
    probe = asyncio.ensure_future(asyncio.to_thread(lambda: None))
    try:
        yield probe
        assert not probe.done(), "the default pool was not saturated"
    finally:
        release.set()
        await asyncio.gather(*parked, probe)
        default.shutdown(wait=True)
