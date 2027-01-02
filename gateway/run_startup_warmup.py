"""The boot warm-up of the first turn's machinery, bound onto ``GatewayRunner`` through ``GatewayStartupMixin``.

``gateway.run`` internals are imported lazily inside method bodies (import cycle),
so ``patch("gateway.run.X")`` keeps intercepting them at call time.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from contextvars import copy_context
from typing import TYPE_CHECKING, Optional

from gateway.run_shutdown import _log_suppressed

if TYPE_CHECKING:
    from gateway.config import GatewayConfig

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


class GatewayStartupWarmupMixin:
    """Warm the turn machinery beside the start, and say how long to wait for it."""

    _startup_warmup_task: Optional[asyncio.Future] = None
    _startup_warmup_over: Optional[threading.Event] = None  # the task's end, for turns on worker threads
    _startup_warmup_deadline: float = 0.0
    _sdk_warmup_task: Optional[asyncio.Future] = None  # best-effort SDK warm-up, retained; the gate never awaits it

    if TYPE_CHECKING:
        config: GatewayConfig

    def _start_startup_warmup(self) -> None:
        """Kick off the boot turn-machinery warm-up so it overlaps the network-bound platform
        connects. READY does not wait for it: the inbound gate and each turn do (bounded)."""
        from gateway.run import _startup_warmup_timeout_secs
        timeout = _startup_warmup_timeout_secs()
        if timeout <= 0:
            self._startup_warmup_task = None
            return
        over = self._startup_warmup_over = threading.Event()
        self._startup_warmup_deadline = time.monotonic() + timeout
        self._startup_warmup_task = asyncio.ensure_future(self._warm_turn_prerequisites())
        self._startup_warmup_task.add_done_callback(lambda _task: over.set())

    def wait_for_startup_warmup(self, stopped: Callable[[], bool]) -> bool:
        """A turn's own wait for the warm-up, on its worker thread: the gateway is attachable before it
        ends, and Desktop, CLI and API turns never pass the inbound gate (#99373). False once *stopped*."""
        over = self._startup_warmup_over
        while over is not None and not over.is_set() and (left := self._startup_warmup_deadline - time.monotonic()) > 0:
            if stopped():
                return False
            over.wait(min(left, 0.25))
        return True

    async def _run_boot_probe_in_launch_scope(self, fn):
        """Run a boot probe on the default executor, under the LAUNCH profile's scope when multiplexing (the
        ``_discover_gateway_mcp_tools`` shape): probes read profile-scoped secrets, which fail closed unscoped.
        ``copy_context`` carries the contextvars across the hop. A SystemExit (remote config) skips the probe."""
        loop = asyncio.get_running_loop()
        try:
            if getattr(self.config, "multiplex_profiles", False):
                from gateway.run import _async_profile_runtime_scope
                from hermes_constants import get_hermes_home
                try:
                    async with _async_profile_runtime_scope(get_hermes_home()):
                        return await loop.run_in_executor(None, copy_context().run, fn)
                except Exception:  # as load_gateway_config_for_runner: no scope, so the probe runs unscoped
                    logger.debug("multiplex launch-scope entry failed for boot probe %s; running unscoped",
                                 getattr(fn, "__name__", fn), exc_info=True)
            return await loop.run_in_executor(None, copy_context().run, fn)
        except SystemExit as exc:  # a warm-up must never end the event loop
            logger.warning("Boot probe %s skipped: config read exited (%s)", getattr(fn, "__name__", fn), exc)

    async def _warm_turn_prerequisites(self) -> None:
        """Initialize turn machinery on an executor thread before the gate opens. Never raises: a
        failed warm-up degrades to lazy init and must not block startup."""
        from gateway.run import _warm_turn_machinery_sync
        with _log_suppressed(
            logging.WARNING, "Turn-machinery warm-up failed; first inbound turn will initialize lazily",
            exc_info=True,
        ):
            t0 = time.monotonic()
            tool_count = await self._run_boot_probe_in_launch_scope(_warm_turn_machinery_sync)
            logger.info(
                "Turn machinery warmed in %.1fs (%d tool schema(s) materialized)",
                time.monotonic() - t0, tool_count or 0,
            )
        # Best effort, after the required probes and outside the inbound gate (nothing awaits it): the
        # OpenAI SDK import + platform headers the first chat's request would otherwise pay (~2 s cold).
        from agent.turn_preload import finish_boot_warmup
        self._sdk_warmup_task = asyncio.ensure_future(self._run_boot_probe_in_launch_scope(finish_boot_warmup))

    async def _await_startup_warmup(self) -> None:
        """Bounded wait for the boot warm-up. On timeout the gate opens anyway (availability outranks
        prompt completeness for a WEDGED init); the warm-up continues and a late failure is logged."""
        from gateway.run import _startup_warmup_timeout_secs
        task = getattr(self, "_startup_warmup_task", None)
        if task is None or task.done():
            return
        timeout = _startup_warmup_timeout_secs()
        if timeout <= 0:
            return
        await self._wait_bounded_or_release(  # ty: ignore[missing-attribute]  # GatewayStartupMixin
            {task}, timeout,
            "Turn-machinery warm-up still running after %.0fs; opening inbound gate anyway — the "
            "first turn may see lazily initialized machinery (#99373). Warm-up continues in the background.",
            "boot turn-machinery warm-up failed after gate release", level=logging.DEBUG,
        )
