"""The service unit a systemd-supervised gateway recorded for its home.

``gateway_runtime_service`` finds a home's unit under the name Hermes gives the ones it installs
itself. One a deployment names its own (a NixOS module, a hand-written ``hermes-agent.service``)
is invisible to that lookup: between two of its runs a client found no live gateway and no
service, started an unmanaged gateway, and that gateway held the host lock until it idled out
while the unit restarted into exit 75 every few seconds.

The gateway states its unit in ``gateway_state.json`` (``gateway.status._get_supervisor_fields``),
so this lookup needs no definition check: a gateway of this home proved the unit's ``MainPID`` was
its own before recording the name.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Callable, Sequence

from gateway.status import _RUNTIME_STATUS_FILE, read_runtime_status
from hermes_cli.gateway_runtime_service import ExistingService, RuntimeStartError

_PROPERTIES = "LoadState,ActiveState"


def plain_service_name(value: object) -> bool:
    """Whether *value* is a bare ``<name>.service``: one ``systemctl`` argument that can never be
    read as an option, a path, or a list."""
    name = value[:-8] if isinstance(value, str) and value.endswith(".service") else ""
    return bool(name) and name[0].isascii() and name[0].isalnum() and all(
        char.isascii() and (char.isalnum() or char in "_.@:\\-") for char in name)


def recorded_systemd(
    home: Path, deadline: float, *, run: Callable[..., subprocess.CompletedProcess],
    systemctl_cmd: Callable[[bool], Sequence[str]],
) -> ExistingService | None:
    """The unit a systemd-supervised gateway of *home* recorded, when a manager still has it.

    It is handled like a unit Hermes installed: waited for while it activates or runs, started
    when inactive, refused by name when it failed, is masked, or cannot be loaded. None when the
    home never recorded a unit, or no manager knows it any more (removed or renamed: the record is
    stale and the home is unmanaged again). A manager that does not answer raises instead.
    """
    record = read_runtime_status(home / _RUNTIME_STATUS_FILE)
    if not isinstance(record, dict):
        return None
    unit = record.get("supervisor_unit")
    if record.get("supervisor") != "systemd" or not isinstance(unit, str) or not plain_service_name(unit):
        return None
    scope = record.get("supervisor_scope")
    scopes = {"user": (False,), "system": (True,)}.get(scope) if isinstance(scope, str) else None
    for system in scopes or (False, True):
        command = systemctl_cmd(system)
        try:
            result = run([*command, "show", unit, "--no-pager", f"--property={_PROPERTIES}"], deadline)
        except TimeoutError:
            # The client's deadline (``remaining``): never read as a home without a unit.
            raise
        except OSError:
            # No manager on this scope to ask (no systemctl, no user bus); the other one may have the unit.
            continue
        props = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        # A masked unit reports ``LoadState=masked``, like a removed one reports ``not-found``.
        load = props.get("LoadState")
        if result.returncode or load in {None, "not-found"}:
            continue
        state = props.get("ActiveState")
        runs = f"the gateway of this home runs as {unit}"
        see = f"systemctl {'--user ' if not system else ''}status {unit}"
        if load == "masked":
            raise RuntimeStartError("service_masked", detail=f"{runs}, which is masked; see: {see}")
        if state == "deactivating":
            raise RuntimeStartError("service_draining", "draining",
                                    detail=f"{runs}, which is draining; see: {see}")
        if state not in {"inactive", "active", "activating", "reloading", "failed"}:
            raise RuntimeStartError("service_state_unknown", detail=(
                f"{runs}, which is in a state this client does not know ({state}); see: {see}"))
        if state == "failed":
            raise RuntimeStartError("service_failed", detail=f"{runs}, which failed; see: {see}")
        if load != "loaded":
            raise RuntimeStartError("service_failed", detail=(
                f"{runs}, which systemd cannot load (LoadState={load}); see: {see}"))
        return ExistingService("systemd", tuple([*command, "--no-ask-password", "start", unit]),
                               state != "inactive")
    return None
