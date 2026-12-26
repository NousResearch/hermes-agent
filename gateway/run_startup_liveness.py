"""Startup loop guards, separate from the gateway startup coordinator."""
import asyncio
import logging
import os

from gateway.run_shutdown import _log_suppressed
from gateway.shutdown_watchdog import (
    DEFAULT_LOOP_WATCHDOG_INTERVAL_S, DEFAULT_LOOP_WATCHDOG_MAX_STRIKES,
    DEFAULT_LOOP_WATCHDOG_TIMEOUT_S, resolve_gil_backstop_timeout,
)

logger = logging.getLogger("gateway.run")


def start_loop_liveness_guards(self, loop: asyncio.AbstractEventLoop) -> None:
    """Arm the selector floor (with GIL-independent C backstop outside pytest) and out-of-loop
    watchdog before adapters. Disabled entirely with ``gateway.loop_watchdog: false`` in
    config.yaml (config-only knob).

    See #69089, #176729.
    """
    from gateway.shutdown_watchdog import _arm_loop_floor_timer, start_loop_liveness_watchdog
    from gateway.run import _load_gateway_config
    from hermes_state_loop_guard import install_from_config
    install_from_config(_load_gateway_config())  # gateway.sessiondb_loop_guard (debug, default off)
    config = getattr(self, "config", None)
    if config is not None and not getattr(config, "loop_watchdog", True):
        return
    # getattr defaults cover config=None test paths; loaded values are already clamped.
    probe_interval = float(getattr(config, "loop_watchdog_probe_interval_s", DEFAULT_LOOP_WATCHDOG_INTERVAL_S))
    probe_timeout = float(getattr(config, "loop_watchdog_probe_timeout_s", DEFAULT_LOOP_WATCHDOG_TIMEOUT_S))
    max_strikes = int(getattr(config, "loop_watchdog_max_strikes", DEFAULT_LOOP_WATCHDOG_MAX_STRIKES))
    gil_backstop = (
        None
        if os.environ.get("PYTEST_CURRENT_TEST")
        else resolve_gil_backstop_timeout(
            probe_interval=probe_interval, probe_timeout=probe_timeout, max_strikes=max_strikes,
        )
    )
    if getattr(self, "_loop_floor_timer_handle", None) is None:
        with _log_suppressed(logging.DEBUG, "Failed to arm gateway loop floor timer", exc_info=True):
            self._loop_floor_timer_handle = _arm_loop_floor_timer(loop, gil_backstop_timeout=gil_backstop)
    floor_handle = getattr(self, "_loop_floor_timer_handle", None)
    on_loop_closed = getattr(floor_handle, "cancel", None) if floor_handle is not None else None
    watchdog = getattr(self, "_loop_liveness_watchdog", None)
    if watchdog is None or not watchdog.is_alive():
        try:
            self._loop_liveness_watchdog = start_loop_liveness_watchdog(
                loop,
                probe_interval=probe_interval,
                probe_timeout=probe_timeout,
                max_strikes=max_strikes,
                on_loop_closed=on_loop_closed,
            )
        except Exception:
            logger.debug("Failed to start gateway loop liveness watchdog", exc_info=True)
