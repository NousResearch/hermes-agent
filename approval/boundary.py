"""What an approval card says about the boundary a command runs inside.

``runs_on`` names the backend; that alone cannot tell the person whether the command acts on the
agent's tool host or on their own computer, whether that backend is reachable, what it can see on
disk, or whether it has network. :func:`boundary_facts` answers those from what Hermes actually
knows, and labels each fact by how it knows it:

* ``verified``: checked live for this call (the Desktop device route is connected; the local
  backend is this very process). Only availability is ever checked live.
* ``configured``: read from the terminal configuration or implied by the backend, not probed (a
  Docker volume list, ``docker_network`` / a ``--network`` in ``docker_extra_args``, a local or
  device command having no sandbox limit, a remote sandbox that has not been contacted yet).
* ``unknown``: Hermes has no fact to show (a plugin backend's mounts or network policy).

``unavailable`` is reserved for a backend the call asked for that is not reachable right now (the
user's computer is not connected). The card then says so; nothing falls back to another backend.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager

_REMOTE_SANDBOX = frozenset({"modal", "managed_modal", "daytona", "vercel_sandbox"})

_availability_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "approval_boundary_availability", default=None)


@contextmanager
def availability(state: str | None):
    """Pin the availability a caller checked before the guard runs (the terminal batch checks the
    device route itself, since it prepares consent before ``device_dispatch`` would)."""
    token = _availability_override.set(state)
    try:
        yield
    finally:
        _availability_override.reset(token)


def _docker_mounts(config: dict) -> list[str]:
    """Container-side targets only (host paths are the user's; the card needs the scope), in the
    order DockerEnvironment binds them: the cwd, ``docker_volumes``, then the persistent sandbox's
    ``/root`` and ``/workspace`` (``container_persistent``, on by default)."""
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _volume_spec_parts
    volumes = [p for p in map(_volume_spec_parts, config.get("docker_volumes") or []) if p]
    taken = {container.rstrip("/") for _, container, _ in volumes}
    targets: list[str] = []
    if config.get("docker_mount_cwd_to_workspace"):
        targets.append("/host-cwd" if "/workspace" in taken else "/workspace")
    targets += [container + (" (read-only)" if "ro" in mode.split(",") else "") for _, container, mode in volumes]
    if config.get("container_persistent", True):
        taken.update(targets)
        targets += [d for d in ("/root", "/workspace") if d not in taken]
    return targets


def _docker_network(config: dict) -> str:
    """``off`` under ``docker_network: false`` or a ``--network none`` in ``docker_extra_args`` (the
    backend refuses any other mode with the former), else ``on``."""
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _extra_args_network_mode
    if not config.get("docker_network", True):
        return "off"
    return "off" if _extra_args_network_mode(config.get("docker_extra_args") or []) == "none" else "on"


def boundary_facts(env_type: str, config: dict | None = None, *, has_host_access: bool = False) -> dict:
    """The facts an approval card shows about where *env_type* runs (see the module docstring)."""
    config = config or {}
    pinned = _availability_override.get()
    if env_type == "device":
        # Reached only through tools.user_device.dispatch, which refuses unless the route is
        # connected, so a guard running here has just seen it live.
        # Its files and network are what having no sandbox implies, not something checked.
        return {"host": "device", "availability": pinned or "verified",
                "mounts": {"scope": "device", "source": "configured"},
                "network": {"policy": "unrestricted", "source": "configured"}}
    facts: dict = {"host": "tool_host"}
    if env_type in ("", "local"):
        facts.update(availability=pinned or "verified",
                     mounts={"scope": "host", "source": "configured"},
                     network={"policy": "unrestricted", "source": "configured"})
    elif env_type == "docker":
        # The docker_* keys describe this backend only; podman/singularity plugins fall to unknown.
        mounts: dict = {"scope": "listed", "source": "configured", "paths": _docker_mounts(config)}
        if has_host_access:
            mounts["host_access"] = True
        facts.update(availability=pinned or "configured", mounts=mounts,
                     network={"policy": _docker_network(config), "source": "configured"})
    elif env_type == "ssh":
        facts.update(availability=pinned or "configured",
                     mounts={"scope": "host", "source": "configured"},
                     network={"policy": "unknown", "source": "unknown"})
    else:
        # Remote sandboxes and plugin backends: Hermes does not read their mounts or egress rules.
        facts.update(availability=pinned or ("configured" if env_type in _REMOTE_SANDBOX else "unknown"),
                     mounts={"scope": "unknown", "source": "unknown"},
                     network={"policy": "unknown", "source": "unknown"})
    return facts
