"""Select the setup pool at the turn boundary, not for background users of the same store."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from functools import partial

from gateway.turn_executor import _UnboundedThreadExecutor

logger = logging.getLogger(__name__)

# One registry for lazy construction, initialization and shutdown. Fresh probes
# and budget reads keep default capacity but neither shares the background queue.
def _housekeeping_executor_factory():
    """Build the housekeeping pool, honouring the ``housekeeping_max_workers`` config knob.

    Width comes from the live runner's already-loaded config (authoritative; no independent
    re-load that could fail). When no runner is registered yet (early import, bare tests) the
    historical width (4) is used silently — that case is expected and documented. When a runner
    IS present but its config cannot yield a width, the fallback is logged loudly rather than
    cached silently, so a misconfigured knob is observable instead of quietly pinning width 4.
    """
    workers = 4
    runner = None
    try:
        from gateway.run import _gateway_runner_ref
    except ImportError:
        # Module not importable yet = intentional early-import / bare-test context: quiet.
        runner = None
    else:
        # Module imported: resolve the runner. Any failure here is unexpected (the factory
        # only runs post-init) and must be observable, not silently folded into no-runner.
        try:
            runner = _gateway_runner_ref()
        except Exception:
            logger.warning(
                "housekeeping factory could not resolve the gateway runner ref; "
                "falling back to width 4",
                exc_info=True,
            )
            runner = None
    if runner is not None:
        # Runner is live: its config is authoritative. A missing/None config or an
        # unreadable width is a real misconfiguration — surface it instead of silently
        # caching the fallback width (an intentional default is distinguishable from a
        # broken one: config present + attribute absent is the documented default).
        cfg = getattr(runner, "config", None)
        if cfg is None:
            logger.warning(
                "housekeeping_max_workers unavailable: live runner has no config object; "
                "pinning housekeeping pool to fallback width 4",
            )
        else:
            # A missing sentinel (not a falsy default) so a present-but-falsy width
            # (0/None/False/"") is treated as invalid config and warned, not silently
            # defaulted. Upstream _coerce_int rejects these for real config; this catches
            # hand-built configs and keeps every runner-present fallback observable.
            _MISSING = object()
            raw = getattr(cfg, "housekeeping_max_workers", _MISSING)
            if raw is _MISSING:
                workers = 4  # knob intentionally unset -> documented default, quiet
            elif not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
                logger.warning(
                    "housekeeping_max_workers=%r is not a positive integer; pinning housekeeping "
                    "pool to fallback width 4 — check the gateway config knob",
                    raw,
                )
            else:
                workers = raw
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
