"""Drain the TUI reader and close quiesced session stores during gateway shutdown."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Any

from gateway.shutdown_watchdog import resolve_shutdown_watchdog_delay

if TYPE_CHECKING:
    from gateway.run_shutdown import GatewayShutdownMixin

logger = logging.getLogger("gateway.run")


async def stop_watcher_and_close(self: Any, timeout: float, ctx: GatewayShutdownMixin._StopContext) -> None:
    """Stop the groups.changed poller before the shared store sweep, even after the last socket left."""
    from gateway.run import GatewayRunner, _await_thread_exit
    # change_watcher functions are rebound to server globals. Do not import a UI during teardown.
    server = sys.modules.get("tui_gateway.server")
    stop = getattr(server, "_stop_change_watcher", None)
    release = getattr(server, "_release_change_watcher_stop", None)
    watcher = stop() if stop is not None else None
    try:
        if watcher is not None:
            remaining = resolve_shutdown_watchdog_delay(timeout) - ctx.elapsed() - 1.0
            ctx.change_watcher_live = not await _await_thread_exit(watcher, timeout=max(0.0, min(3.0, remaining)))
        GatewayRunner._stop_quiesce_and_close_session_dbs(self, timeout, ctx)
    finally:
        if stop is not None and release is not None:
            release()


def close_quiesced_stores(self: Any, ctx: GatewayShutdownMixin._StopContext) -> None:
    """Sweep the store handles once both readers and writers have settled."""
    from gateway.run import GatewayRunner
    from gateway.run_shutdown import GatewayShutdownMixin

    _step = GatewayShutdownMixin._quiet_step
    # Close SQLite session DBs so --replace's new gateway does not hit 'database is locked'.
    # ``_session_db`` may wrap the SessionDB it serves (``_db``): unwrap; ``session_store`` holds ``_db``.
    _self_db = getattr(self, "_session_db", None)
    _self_db = getattr(_self_db, "_db", _self_db)
    store = getattr(self, "session_store", None)
    for _db in (_self_db, getattr(store, "_db", None)):
        if _db is not None and hasattr(_db, "close"):
            _step("SessionDB close error", _db.close)
    # Multiplexed session_store caches one SessionDB per profile; sweep the secondary WAL locks too.
    _sweep = getattr(store, "close_all_db_handles", None)
    if _sweep is not None:
        _step("SessionDB handle sweep error", _sweep)
    # Same sweep for the runner's own per-profile session_search handles.
    _step("Runner SessionDB handle sweep error", lambda: GatewayRunner.close_all_session_db_handles(self))

    def _close_shared() -> None:
        # Shared stores still held in the process-wide registry (tools, cron, mirror, the storage interface).
        # This is the safety net that guarantees no WAL write lock survives past gateway shutdown (#90837).
        from persistence_assembly import close_all_stores
        if closed := close_all_stores():
            logger.debug("Closed %d shared store(s) at shutdown", closed)

    _step("Shared SessionDB close error", _close_shared)
    logger.info("Shutdown phase: SessionDB close done at +%.2fs", ctx.elapsed())
