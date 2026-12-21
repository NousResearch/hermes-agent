"""Deterministic worker contention for gateway routing tests."""
import asyncio
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor


def _park_pool(pool, release, *, count=None, timeout=5):
    """Return only once all requested workers are parked, so drain counts are exact."""
    workers = pool._max_workers if count is None else count
    started = threading.Barrier(workers + 1)

    def block():
        started.wait(5)
        release.wait(timeout)

    for _ in range(workers):
        pool.submit(block)
    started.wait(5)


@contextlib.asynccontextmanager
async def _saturated_default_pool():
    """The running loop's default executor with every worker parked until the block exits. Yields a probe
    ``to_thread`` call queued behind them: still pending at the end of the block proves the pool stayed full."""
    loop = asyncio.get_running_loop()
    default = ThreadPoolExecutor(max_workers=2, thread_name_prefix="default-pool")
    loop.set_default_executor(default)
    release = threading.Event()
    _park_pool(default, release, timeout=30)
    probe = asyncio.ensure_future(asyncio.to_thread(lambda: None))
    try:
        yield probe
        assert not probe.done(), "the default pool was not saturated"
    finally:
        release.set()
        await probe
        default.shutdown(wait=True)
