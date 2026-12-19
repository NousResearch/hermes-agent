"""Process-context checks shared by gateway lifecycle callers."""

import logging
import os

from gateway import status, systemd_scope

logger = logging.getLogger(__name__)


def _gateway_lifecycle_guard_pid() -> int | None:
    """The supervised gateway itself or the active profile's validated gateway ancestor."""
    try:
        if systemd_scope._is_supervised_gateway_process():
            return os.getpid()
        gateway_pid = status.get_running_pid(cleanup_stale=False)
        if gateway_pid is None or gateway_pid == os.getpid():
            return None
        # The CLI facade calls this helper; defer its import to avoid a cycle.
        from hermes_cli.gateway import _is_pid_ancestor_of_current_process

        return gateway_pid if _is_pid_ancestor_of_current_process(gateway_pid) else None
    except Exception:
        # Unreadable identity metadata must not turn a lifecycle CLI call into a crash.
        logger.debug("Could not verify gateway process ancestry", exc_info=True)
        return None
