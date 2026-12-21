"""Select the setup pool at the turn boundary, not for background users of the same store."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from functools import partial


GATEWAY_POOL_ATTRS = (
    "_executor", "_housekeeping_executor", "_turn_setup_executor",
    "_compression_probe_executor", "_compression_decision_executor", "_hold_budget_executor",
)

# Keep lock reads separate: a cancelled decision may still occupy
# its physical thread, so fresh turns must have capacity that decisions cannot borrow.
DECISION_PROBE = ContextVar("gateway_decision_probe", default=False)


def compression_pool(decision: bool) -> ThreadPoolExecutor:
    lane = "decision" if decision else "fresh"
    # Fresh reads retain the default executor's capacity, without its background queue.
    return ThreadPoolExecutor(max_workers=2 if decision else None, thread_name_prefix=f"hermes-gateway-compress-{lane}")


def hold_budget_pool() -> ThreadPoolExecutor:
    # The deadline must be readable even when both lock-reader lanes are wedged.
    # Match the original default executor capacity without sharing its background queue.
    return ThreadPoolExecutor(thread_name_prefix="hermes-gateway-hold-budget")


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
    return await _offload(runner, "_get_turn_setup_executor", func, args, kwargs)


async def read_hold_budget(runner):
    return await _offload(runner, "_get_hold_budget_executor", runner._hygiene_turn_hold_budget, (), {})


async def run_compression_probe_io(runner, func, /, *args, **kwargs):
    return await _offload(runner, "_get_compression_probe_executor", func, args, kwargs,
                          decision=DECISION_PROBE.get())


async def _offload(runner, getter, func, args, kwargs, **pool_options):
    get_pool = getattr(type(runner), getter, None)
    if get_pool is None:
        return await asyncio.to_thread(func, *args, **kwargs)
    return await run_pool_io(get_pool(runner, **pool_options), func, *args, **kwargs)


async def run_store_setup(runner, operation, /, *args, **kwargs):
    """Run an AsyncSessionStore call's sync target on the setup pool; await anything else (an async
    double, a patched override, a decorated call) as-is."""
    from gateway.session import session_store_sync_target

    sync = session_store_sync_target(operation)
    if sync is not None:
        return await run_setup_io(runner, sync, *args, **kwargs)
    return await operation(*args, **kwargs)
