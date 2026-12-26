"""Stop a gateway whose checkout was moved back to a release that predates the gateway runtime.

Downgrading is unsupported, but a manual ``git checkout <older release>`` under a running gateway
leaves this process serving every local session from code the tree no longer has. Older clients
cannot attach to it, and older ``hermes gateway run`` refuses because this process still holds the
profile. Nothing on the older side knows how to stop it. So the gateway watches its own tree, using the boot
revision ``gateway.code_skew`` records. Once the checkout has provably moved (two consecutive
reads, never while an update holds the tree) to code whose schema sources lack the runtime
ledger, it logs why and stops with the normal drain (a hard exit if that stop fails on the older
tree). The stop is a plain stop, never a restart of this process, but it exits with the
service-restart code (75): systemd relaunches on any exit, while the launchd plist's
``KeepAlive.SuccessfulExit=false`` parks exit 0 and would leave the gateway down for good. Either
supervisor then starts the older release's own gateway from the tree on disk. Every uncertain read
keeps it up.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Callable, Optional

from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE
from hermes_cli._startup_fast import project_root_str
from hermes_cli.update_downgrade_guard import SCHEMA_SOURCES, defines_runtime

logger = logging.getLogger(__name__)

POLL_S = 30.0
_CONFIRMATIONS = 2
_PROJECT_ROOT = Path(project_root_str())


def tree_predates_runtime(root: Path = _PROJECT_ROOT) -> bool:
    """True only when the checkout's schema sources (the state-store modules, the SQLite backend's schema)
    are readable and none defines the ledger."""
    try:
        sources = [path.read_text(encoding="utf-8-sig", errors="replace")
                   for pattern in SCHEMA_SOURCES for path in root.glob(pattern)]
    except OSError:
        return False  # mid-checkout or unreadable: proves nothing
    return bool(sources) and not defines_runtime(sources)


def downgrade_reason(skew, *, update_in_progress: bool, predates: Callable[[], bool]) -> Optional[str]:
    """The log line when this gateway must stop for a downgraded tree, else None."""
    if not skew or update_in_progress or not predates():
        return None
    return ("This gateway loaded {}, but its checkout is now at {}, a release that predates the gateway "
            "runtime. Downgrading is unsupported; stopping so the service manager starts the older "
            "release's own gateway.".format(*tuple(skew)))


async def _stop_or_exit(runner, *, hard_exit: Callable[[int], None] = os._exit) -> None:
    """The normal drain, and a hard exit if it raises. The stop path lazily imports modules that
    the older tree on disk no longer has; a stop that raised never sets the shutdown event and has
    already disarmed its own watchdog, so without this the process idles on forever."""
    try:
        await runner.stop()
    except Exception:  # health: allow BLE001 -- any failure of the stop on a downgraded tree ends the same way
        logger.exception("Gateway stop failed on the downgraded checkout; exiting now")
        hard_exit(1)


async def runtime_downgrade_watcher(runner, *, poll_s: float = POLL_S, skew_fn=None, update_probe=None,
                                    predates=tree_predates_runtime, max_polls: Optional[int] = None) -> None:
    """Supervised gateway watcher: ``runner.stop()`` after ``_CONFIRMATIONS`` consecutive downgrade reads.

    The probes are bound here, at gateway start: a lazy import after the tree moved would load the
    older release's module into this process."""
    skew_is_noop = False
    if skew_fn is None:
        from gateway import code_skew as _code_skew
        skew_fn = _code_skew.detect_code_skew
        # Non-git installs snapshot no boot fingerprint, so detect_code_skew can never report skew.
        skew_is_noop = getattr(_code_skew, "_boot_fingerprint", None) is None
    if update_probe is None:
        from hermes_cli.update_lock import update_in_progress as update_probe
    observe_skew: Callable = skew_fn
    observe_update: Callable[[], bool] = update_probe

    def _read() -> Optional[str]:
        skew = observe_skew()
        if not skew:
            return None  # downgrade_reason also returns None before probing the update lock
        try:
            busy = observe_update()
        except Exception:  # health: allow BLE001 -- an unreadable update lock cannot prove the swap is over
            busy = True
        return downgrade_reason(skew, update_in_progress=busy, predates=predates)

    seen = polls = 0
    while getattr(runner, "_running", False) and (max_polls is None or polls < max_polls):
        polls += 1
        reason = None if skew_is_noop else await asyncio.to_thread(_read)
        seen = seen + 1 if reason else 0
        if seen >= _CONFIRMATIONS:
            logger.error("%s", reason)
            runner._exit_reason = reason
            # A confirmed downgrade past a free update lock means the tree on disk is
            # the operator's settled choice. Exit with the service-restart code so the
            # supervisor relaunches and the settled tree serves — systemd's
            # Restart=always already does this on any exit; the launchd plist
            # (KeepAlive SuccessfulExit=false) parks exit 0, which would leave the
            # gateway down until a human notices. The stop itself stays a plain stop:
            # the relaunch runs whatever release is on disk, not this process.
            runner._exit_code = GATEWAY_SERVICE_RESTART_EXIT_CODE
            # Detached, strongly held: stop() cancels every background task, this watcher included,
            # and a stop awaited from here would be cancelled with it (the #12875 class).
            runner._runtime_downgrade_stop = asyncio.get_running_loop().create_task(_stop_or_exit(runner))
            return
        await asyncio.sleep(poll_s)
