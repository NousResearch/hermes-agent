"""``hermes gateway restart --when-idle``: ask the live gateway to restart once it is idle.

``gateway/restart_when_idle.py`` already does this for ``/restart`` and ``pause-for-update``.
The CLI restart path still refuses while sessions are live unless ``--yes`` interrupts them.
Desktop uses ``--when-idle`` for a stale but still-working owner, and ``--yes`` only when that
owner's recorded install is gone or was replaced.
"""

from __future__ import annotations

import sys

# Server handler waits up to 5s; the client needs a little more headroom.
_CLIENT_TIMEOUT_S = 7.0


def apply_restart_live_session_policy(args) -> bool:
    """Return True when an idle restart was scheduled and ``_cmd_restart`` must stop.

    An older gateway that does not know ``restart-when-idle``, or a gateway with no
    control socket, falls through to the live-session guard so an idle owner can still
    restart and a busy owner refuses without being interrupted.
    """
    if getattr(args, "when_idle", False) and not getattr(args, "interrupt", False):
        if getattr(args, "all", False):
            from hermes_cli.setup import print_error

            print_error("--when-idle cannot be combined with --all")
            sys.exit(2)
        if schedule_restart_when_idle(args) == "scheduled":
            return True
    from hermes_cli.gateway_lifecycle_guards import refuse_while_sessions_live

    refuse_while_sessions_live("restart", args)
    return False


def schedule_restart_when_idle(args) -> str:
    """Ask the running gateway to restart when idle.

    Returns ``"scheduled"`` or ``"unsupported"``. A gateway that understood the verb
    and refused exits 1. ``args`` only selected this path.
    """
    from gateway.control_socket import query_gateway_control_response
    from hermes_cli.gateway import get_hermes_home
    from hermes_cli.setup import print_error, print_success

    del args
    home = get_hermes_home()
    answer, reached, error = query_gateway_control_response(
        home, "restart-when-idle", timeout=_CLIENT_TIMEOUT_S)
    if not reached or (answer is None and (error is None or str(error).lower().startswith("unknown verb"))):
        return "unsupported"
    if not isinstance(answer, dict) or not answer.get("scheduled"):
        detail = ""
        if isinstance(answer, dict):
            detail = str(answer.get("detail") or answer.get("error") or "")
        elif error:
            detail = str(error)
        print_error(
            "Could not schedule a restart when the gateway is idle"
            + (f": {detail}" if detail else ". The gateway did not accept the request.")
        )
        sys.exit(1)
    waiting = answer.get("waiting_on") or []
    print_success("Restart scheduled for when the gateway is idle")
    if waiting:
        print(f"  Waiting on {len(waiting)} live unit(s); current work keeps running.")
    return "scheduled"
