"""Keep ``hermes update`` from restarting a system gateway unit that would launch the old runtime.

The update rewrites the invoking home's system unit only when it runs as root
(``update_launch_files``); a non-root updater can still restart that unit (passwordless sudo) or make
it respawn (the graceful SIGUSR1 drain plus ``Restart=always``). When the installed ``ExecStart`` is
not the command this install generates, that restart boots the previous interpreter against the
new dependency environment and every turn fails while the update reports success (#151375). Such a
unit is left running and reported as not restarted, with the root command that refreshes it.
Drift outside ``ExecStart`` (a template directive) still restarts, as before.
"""

from __future__ import annotations

import os
import shlex

from hermes_cli.update_fleet_scope import _definition_command


def _expected_exec_start(unit_path) -> list[str]:
    from hermes_cli.gateway import _read_systemd_user_from_unit, generate_systemd_unit

    text = generate_systemd_unit(system=True, run_as_user=_read_systemd_user_from_unit(unit_path))
    for line in text.splitlines():
        if line.startswith("ExecStart="):
            return shlex.split(line[len("ExecStart="):].lstrip("-@:+!"))
    return []


def system_unit_launches_stale_runtime(svc_name: str, scope: str) -> bool:
    """True when *svc_name* is this home's system unit and its ``ExecStart`` differs from the
    generated one; the unit's ``HERMES_HOME`` (adopted by the comparison) never leaks out.

    Past the commit point the generator would load the new tree's plugins into this process, so
    the check is skipped there (the restart then behaves as before)."""
    if scope != "system":
        return False
    from hermes_cli.gateway import get_service_name, get_systemd_unit_path, systemd_unit_is_current
    from hermes_cli.update_cmd_commit import past_commit_point

    if svc_name != get_service_name() or past_commit_point():
        return False
    unit_path = get_systemd_unit_path(system=True)
    if not unit_path.exists():
        return False
    launch_home = os.environ.get("HERMES_HOME")
    try:
        installed = _definition_command(unit_path)
        # No ExecStart line (a drop-in owns it) is not evidence of a stale runtime.
        if not installed or systemd_unit_is_current(system=True):
            return False
        return installed != _expected_exec_start(unit_path)
    finally:
        if launch_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = launch_home


def warn_stale_system_unit_left_running(svc_name: str) -> None:
    print(
        f"  ⚠ {svc_name} still launches the previous Hermes runtime, and this non-root update cannot\n"
        f"    rewrite /etc/systemd/system. Restarting it would boot the old interpreter against the\n"
        f"    new dependencies, so it was left running on the previous code.\n"
        f"    Refresh and restart it as root:\n"
        f"      sudo hermes gateway restart --system"
    )
