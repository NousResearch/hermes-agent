"""Select the setup pool at the turn boundary, not for background users of the same store."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from functools import partial

from gateway.turn_executor import _UnboundedThreadExecutor

# One registry for lazy construction, initialization and shutdown. Fresh probes
# and budget reads keep default capacity but neither shares the background queue.
def _housekeeping_executor_factory():
    """Build the housekeeping pool, honouring the ``housekeeping_max_workers`` config knob.

    Width comes from the live runner's already-loaded config (authoritative; no independent
    re-load that could fail and silently cache a fallback width). Falls back to the historical
    width (4) only when no runner is registered yet (early import, bare tests), so the factory
    never fails to build a pool.
    """
    workers = 4
    try:
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
        if runner is not None:
            workers = max(1, int(getattr(getattr(runner, "config", None), "housekeeping_max_workers", 4) or 4))
    except Exception:
        pass
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hermes-gateway-hk")


GATEWAY_POOLS = {
    "_executor": partial(_UnboundedThreadExecutor, thread_name_prefix="hermes-gateway"),
    "_housekeeping_executor": _housekeeping_executor_factory,
    "_turn_setup_executor": partial(ThreadPoolExecutor, 8, thread_name_prefix="hermes-gateway-setup"),
    # Resolving toolsets for display can wait on an auth refresh. Keep store slots free.
    "_display_executor": partial(ThreadPoolExecutor, thread_name_prefix="hermes-gateway-display"),
    "_compression_probe_executor": partial(ThreadPoolExecutor, thread_name_prefix="hermes-gateway-compress-fresh"),
    "_compression_decision_executor": partial(ThreadPoolExecutor, 2, thread_name_prefix="hermes-gateway-compress-decision"),
    "_hold_budget_executor": partial(ThreadPoolExecutor, thread_name_prefix="hermes-gateway-hold-budget"),
}

# Keep lock reads separate: a cancelled decision may still occupy
# its physical thread, so fresh turns must have capacity that decisions cannot borrow.
DECISION_PROBE = ContextVar("gateway_decision_probe", default=False)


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
    return await _offload(runner, "_turn_setup_executor", func, *args, **kwargs)


async def read_display_settings(runner, source):
    return await _offload(runner, "_display_executor", runner._run_agent_display_settings, source)


async def read_hold_budget(runner):
    return await _offload(runner, "_hold_budget_executor", runner._hygiene_turn_hold_budget)


async def run_compression_probe_io(runner, func, /, *args, **kwargs):
    attr = "_compression_decision_executor" if DECISION_PROBE.get() else "_compression_probe_executor"
    return await _offload(runner, attr, func, *args, **kwargs)


async def _offload(runner, attr, func, /, *args, **kwargs):
    get_pool = getattr(type(runner), "_get_or_create_pool", None)
    if get_pool is None:
        return await asyncio.to_thread(func, *args, **kwargs)
    return await run_pool_io(get_pool(runner, attr), func, *args, **kwargs)


async def run_store_setup(runner, operation, /, *args, **kwargs):
    """Run an AsyncSessionStore call's sync target on the setup pool; await anything else (an async
    double, a patched override, a decorated call) as-is."""
    from gateway.session import session_store_sync_target

    sync = session_store_sync_target(operation)
    if sync is not None:
        return await run_setup_io(runner, sync, *args, **kwargs)
    return await operation(*args, **kwargs)
