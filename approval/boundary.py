"""What an approval card says about the boundary a command runs inside.

``runs_on`` names the backend; that alone cannot tell the person whether the command acts on the
agent's tool host or on their own computer, whether that backend is reachable, what it can see on
disk, or whether it has network. :func:`boundary_facts` answers those from what Hermes actually
knows, and labels each fact by how it knows it:

* ``verified``: checked live for this call (the Desktop device route is connected; the local
  backend is this very process).
* ``configured``: read from the terminal configuration, not probed (a Docker volume list, a
  ``docker_network`` flag, a remote sandbox that has not been contacted yet).
* ``unknown``: Hermes has no fact to show (a plugin backend's network policy).

``unavailable`` is reserved for a backend the call asked for that is not reachable right now (the
user's computer is not connected). The card then says so; nothing falls back to another backend.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager

# Backends whose filesystem and network Hermes configures itself.
_CONTAINER = frozenset({"docker", "singularity", "podman"})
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


def _container_mounts(config: dict) -> list[str]:
    """Container-side targets only: host paths are the user's, and the card needs the scope."""
    targets: list[str] = []
    if config.get("docker_mount_cwd_to_workspace"):
        targets.append("/workspace")
    for spec in config.get("docker_volumes") or []:
        if not isinstance(spec, str) or ":" not in spec:
            continue
        parts = spec.split(":")
        target = parts[1] if len(parts) > 1 else ""
        mode = " (read-only)" if len(parts) > 2 and "ro" in parts[2].split(",") else ""
        if target:
            targets.append(target + mode)
    return targets


def boundary_facts(env_type: str, config: dict | None = None, *, has_host_access: bool = False) -> dict:
    """The facts an approval card shows about where *env_type* runs (see the module docstring)."""
    config = config or {}
    pinned = _availability_override.get()
    if env_type == "device":
        # Reached only through tools.user_device.dispatch, which refuses unless the route is
        # connected, so a guard running here has just seen it live.
        return {"host": "device", "availability": pinned or "verified",
                "mounts": {"scope": "device", "source": "verified"},
                "network": {"policy": "unrestricted", "source": "verified"}}
    facts: dict = {"host": "tool_host"}
    if env_type in ("", "local"):
        facts.update(availability=pinned or "verified",
                     mounts={"scope": "host", "source": "verified"},
                     network={"policy": "unrestricted", "source": "verified"})
    elif env_type in _CONTAINER:
        paths = _container_mounts(config)
        mounts: dict = {"scope": "listed", "source": "configured", "paths": paths}
        if has_host_access:
            mounts["host_access"] = True
        facts.update(availability=pinned or "configured", mounts=mounts,
                     network={"policy": "on" if config.get("docker_network", True) else "off",
                              "source": "configured"})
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
