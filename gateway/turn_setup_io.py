"""Select the setup pool at the turn boundary, not for background users of the same store."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from functools import partial


# Keep the four-worker compression budget split: a cancelled decision may still occupy
# its physical thread, so fresh turns must have capacity that decisions cannot borrow.
DECISION_PROBE = ContextVar("gateway_decision_probe", default=False)


def compression_pool(decision: bool) -> ThreadPoolExecutor:
    lane = "decision" if decision else "fresh"
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"hermes-gateway-compress-{lane}")


class ExecutorShutdownError(RuntimeError):
    """The gateway fenced its pools for shutdown; distinct from a read that failed."""


def run_pool_io(pool, func, /, *args, **kwargs):
    if kwargs:
        func = partial(func, **kwargs)
    try:
        return asyncio.get_running_loop().run_in_executor(pool, copy_context().run, func, *args)
    except RuntimeError as exc:
        if getattr(pool, "_shutdown", False) and not isinstance(exc, ExecutorShutdownError):
            raise ExecutorShutdownError("Gateway is shutting down; executor unavailable") from exc
        raise


async def run_setup_io(runner, func, /, *args, **kwargs):
    get_pool = getattr(type(runner), "_get_turn_setup_executor", None)
    if get_pool is None:
        return await asyncio.to_thread(func, *args, **kwargs)
    return await run_pool_io(get_pool(runner), func, *args, **kwargs)


async def run_compression_probe_io(runner, func, /, *args, **kwargs):
    """Compression lock and hold-budget reads: their own bounded pool, so reads abandoned by a
    decision timeout keep only compression workers and never queue unrelated turn setup."""
    get_pool = getattr(type(runner), "_get_compression_probe_executor", None)
    if get_pool is None:
        return await asyncio.to_thread(func, *args, **kwargs)
    return await run_pool_io(get_pool(runner, decision=DECISION_PROBE.get()), func, *args, **kwargs)


async def run_store_setup(runner, operation, /, *args, **kwargs):
    """Run an AsyncSessionStore call's sync target on the setup pool; await anything else (an async
    double, a patched override, a decorated call) as-is."""
    from gateway.session import session_store_sync_target

    sync = session_store_sync_target(operation)
    if sync is not None:
        return await run_setup_io(runner, sync, *args, **kwargs)
    return await operation(*args, **kwargs)
