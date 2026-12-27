"""``hermes gateway restart --when-idle``: ask the live gateway to restart once it is idle.

``gateway/restart_when_idle.py`` already does this for ``/restart`` and ``pause-for-update``.
The CLI restart path still refuses while sessions are live unless ``--yes`` interrupts them.
Desktop uses ``--when-idle`` for a stale but still-working owner, and ``--yes`` only when that
owner's recorded install paths are gone.
"""

from __future__ import annotations

import sys


def apply_restart_live_session_policy(args) -> None:
    """Schedule an idle restart when asked; otherwise keep the live-session refusal."""
    if getattr(args, "when_idle", False) and not getattr(args, "interrupt", False):
        schedule_restart_when_idle(args)
        return
    from hermes_cli.gateway_lifecycle_guards import refuse_while_sessions_live

    refuse_while_sessions_live("restart", args)


def schedule_restart_when_idle(args) -> None:
    """Ask the running gateway to restart when idle and exit. Does not interrupt live work."""
    from gateway.control_socket import query_gateway_control
    from hermes_cli.setup import print_error, print_success
    from hermes_cli.gateway import get_hermes_home

    home = get_hermes_home()
    answer = query_gateway_control(home, "restart-when-idle", timeout=5.0)
    if not isinstance(answer, dict) or not answer.get("scheduled"):
        detail = ""
        if isinstance(answer, dict):
            detail = str(answer.get("detail") or answer.get("error") or "")
        print_error(
            "Could not schedule a restart when the gateway is idle"
            + (f": {detail}" if detail else ". The gateway did not accept the request.")
        )
        sys.exit(1)
    waiting = answer.get("waiting_on") or []
    print_success("Restart scheduled for when the gateway is idle")
    if waiting:
        print(f"  Waiting on {len(waiting)} live unit(s); current work keeps running.")
    # The control socket owns the running process; ``args`` only selected this path.
    del args
