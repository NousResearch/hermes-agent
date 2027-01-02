"""Deterministic worker contention for gateway routing tests."""
import asyncio
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch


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


@contextlib.contextmanager
def _default_pool():
    # set_default_executor has no public way to restore an initially unset pool.
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="default-pool") as pool:
        with patch.object(loop, "_default_executor", pool):
            yield pool


@contextlib.asynccontextmanager
async def _saturated_default_pool():
    """The running loop's default executor with every worker parked until the block exits. Yields a probe
    ``to_thread`` call queued behind them: still pending at the end of the block proves the pool stayed full."""
    with _default_pool() as default:
        release = threading.Event()
        _park_pool(default, release, timeout=30)
        probe = asyncio.ensure_future(asyncio.to_thread(lambda: None))
        try:
            yield probe
            assert not probe.done(), "the default pool was not saturated"
        finally:
            release.set()
            await probe
