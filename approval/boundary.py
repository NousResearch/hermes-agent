"""What an approval card says about the boundary a command runs inside.

``runs_on`` names the backend; that alone cannot tell the person whether the command acts on the
agent's tool host or on their own computer, whether that backend is reachable, what it can see on
disk, or whether it has network. :func:`boundary_facts` answers those from what Hermes actually
knows, and labels each fact by how it knows it:

* ``verified``: checked live for this call (the Desktop device route is connected; the local
  backend is this very process). Only availability is ever checked live.
* ``configured``: read from the terminal configuration or implied by the backend, not probed (a
  Docker volume list, the credential/skills/cache dirs the backend mounts read-only on its own, and
  the ``-v`` / ``--mount`` binds in ``docker_extra_args``,
  ``docker_network`` / a ``--network`` there, a local or device command having no sandbox limit, a
  remote sandbox that has not been contacted yet).
* ``unknown``: Hermes has no fact to show (a plugin backend's mounts or network policy, an
  unreadable terminal configuration, a ``--privileged`` or other ``docker_extra_args`` flag whose
  reach the card cannot list).

``unavailable`` is reserved for a backend the call asked for that is not reachable right now (the
user's computer is not connected). The card then says so; nothing falls back to another backend.

A remote worker runs under the ``device`` backend too, but none of the facts above describe it:
:func:`name_machine` names it on the card instead, and the card then carries no boundary.
"""
from __future__ import annotations

import contextvars
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class _ExtraArgs:
    """What ``docker_extra_args`` adds to the card: container-side mount targets, the requested
    network policy, and whether either fact is complete (a flag the card cannot read makes it not)."""
    mounts: tuple[str, ...] = ()
    mounts_known: bool = True
    network: str | None = None  # a card policy, or None when no network flag was given
    network_known: bool = True


# Flags that hand the container host files or devices no bind lists (or a bind the card cannot read).
_UNLISTED_ACCESS_FLAGS = frozenset({"--privileged", "--volumes-from", "--device", "--pid"})
_MOUNT_FLAGS = frozenset({"-v", "--volume", "--mount"})
_NETWORK_POLICY = {"none": "off", "host": "unrestricted", "bridge": "on", "default": "on"}


def _flag_values(args: list) -> list[tuple[str, str | None]]:
    """``(flag, value)`` for every ``--flag value`` / ``--flag=value`` among *args* that the card reads."""
    args = [a for a in args if isinstance(a, str)]  # the backend drops non-string entries too
    pairs: list[tuple[str, str | None]] = []
    for i, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if arg.startswith("-v") and not arg.startswith("-v=") and len(arg) > 2:  # -v/src:/dst
            flag, eq, value = "-v", "=", arg[2:]
        if flag in _UNLISTED_ACCESS_FLAGS:
            pairs.append((flag, value if eq else None))
        elif flag in _MOUNT_FLAGS:
            pairs.append((flag, value if eq else (args[i + 1] if i + 1 < len(args) else None)))
    return pairs


def _mount_target(flag: str, value: str | None) -> str | None:
    """The container-side target of one ``-v`` / ``--volume`` / ``--mount`` (marked read-only), ``""`` for a
    tmpfs (no host files), or None when the card cannot read it."""
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _volume_spec_parts
    if not value:
        return None
    if flag != "--mount":
        parts = _volume_spec_parts(value)
        return parts[1] + (" (read-only)" if "ro" in parts[2].split(",") else "") if parts else None
    fields = dict(f.partition("=")[::2] for f in value.split(","))
    if fields.get("type") == "tmpfs":
        return ""
    target = fields.get("target") or fields.get("dst") or fields.get("destination")
    if not target or not target.startswith("/"):
        return None
    read_only = any(fields.get(key, "false") in ("", "1", "true") for key in ("readonly", "ro"))
    return target + (" (read-only)" if read_only else "")


def _extra_args(config: dict) -> _ExtraArgs:
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _extra_args_network_mode
    extra = config.get("docker_extra_args") or []
    mounts: list[str] = []
    mounts_known = True
    for flag, value in _flag_values(extra):
        if flag in _MOUNT_FLAGS and (target := _mount_target(flag, value)) is not None:
            mounts += [target] if target else []
        else:  # an unreadable bind, or access no bind lists (--privileged, --device, ...)
            mounts_known = False
    # The mode the backend itself reconciles with docker_network (docker refuses a repeated --network).
    mode = _extra_args_network_mode(extra)
    network = None if mode is None else _NETWORK_POLICY.get(mode, "on" if mode and ":" not in mode else None)
    return _ExtraArgs(tuple(mounts), mounts_known, network, mode is None or network is not None)


def _docker_mounts(config: dict, extra: _ExtraArgs) -> list[str]:
    """Container-side targets only (host paths are the user's; the card needs the scope): the cwd,
    ``docker_volumes``, the ``docker_extra_args`` binds and the persistent sandbox's ``/root`` and
    ``/workspace`` (``container_persistent``, on by default) first, then the automatic read-only
    credential/skills mounts (plus the cache dirs when persistent). Writable and configured mounts
    lead so a display cap on the card can only ever drop automatic read-only ones."""
    # health: allow PLC0415 -- credential_files pulls in hermes_cli.config and agent; read only for a docker card
    from terminal_backends.credential_files import readonly_mount_targets
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _container_mount_taken, _free_host_cwd_mount, _volume_spec_parts
    specs = [v for v in config.get("docker_volumes") or [] if isinstance(v, str)]
    volumes = [p for p in map(_volume_spec_parts, specs) if p]
    persistent = config.get("container_persistent", True)
    targets: list[str] = []
    if config.get("docker_mount_cwd_to_workspace"):
        # The backend moves its cwd bind aside only for a docker_volumes claim on /workspace.
        targets.append(_free_host_cwd_mount(specs) if _container_mount_taken(specs, "/workspace") else "/workspace")
    targets += [container + (" (read-only)" if "ro" in mode.split(",") else "") for _, container, mode in volumes]
    targets += extra.mounts
    automatic = [t + " (read-only)" for t in readonly_mount_targets(include_caches=persistent)]
    if persistent:
        taken = {t.removesuffix(" (read-only)").rstrip("/") for t in targets + automatic}
        targets += [d for d in ("/root", "/workspace") if d not in taken]
    return targets + automatic


def _docker_network(config: dict, extra: _ExtraArgs) -> dict:
    """``off`` under ``docker_network: false`` (the backend refuses any other mode with it), else what a
    ``--network`` in ``docker_extra_args`` asks for (``none`` off, ``host`` no sandbox limit, a
    ``container:`` mode unknown), else ``on``."""
    if not config.get("docker_network", True):
        return {"policy": "off", "source": "configured"}
    if not extra.network_known:
        return {"policy": "unknown", "source": "unknown"}
    return {"policy": extra.network or "on", "source": "configured"}


_UNKNOWN_MOUNTS: dict[str, Any] = {"scope": "unknown", "source": "unknown"}
_UNKNOWN_NETWORK: dict[str, Any] = {"policy": "unknown", "source": "unknown"}


def _docker_facts(config: dict | None, has_host_access: bool) -> dict:
    """Mounts and network from the docker_* keys; both unknown when the configuration could not be read."""
    mounts: dict[str, Any]
    network: dict[str, Any]
    if config is None:
        mounts, network = dict(_UNKNOWN_MOUNTS), dict(_UNKNOWN_NETWORK)
    else:
        extra = _extra_args(config)
        mounts = ({"scope": "listed", "source": "configured", "paths": _docker_mounts(config, extra)}
                  if extra.mounts_known else dict(_UNKNOWN_MOUNTS))
        network = _docker_network(config, extra)
    if has_host_access:
        mounts["host_access"] = True
    return {"mounts": mounts, "network": network}


_WORKER_NAME_MAX = 50  # with the suffix below, within the 64 characters Desktop accepts in ``runs_on``


def _remote_worker(env_type: str) -> str | None:
    """The name of the remote worker the guarded call is bound to (``""`` when it has none that can be
    shown), or None when it is not a worker's call: another backend, or the viewer's own computer.
    Read from what dispatch and placement bound, never from the call's arguments."""
    if env_type != "device":
        return None
    # health: allow PLC0415 -- these import approval.gate through tools.terminal_tool; read only for a device card
    from agent.subagents.placement import _sanitize_field
    from tools.builtin.files.state import current_target_id
    from tools.user_device.binding import current_machine_id, route_for_task
    from tools.user_device.routes import current_call
    kind, _, target = current_target_id().partition(":")
    if bound := (target if kind == "device" else "") or current_machine_id():
        return _sanitize_field(bound, _WORKER_NAME_MAX)
    held = current_call.get()
    viewer = route_for_task(held.owner_task_id) if held is not None else None
    return None if held is None or viewer is None or held.route is viewer else ""


def name_machine(env_type: str, description: str) -> tuple[str, str]:
    """``(runs_on, description)`` for a card. A remote worker's ``runs_on`` is its name plus
    ``-remote-worker`` (so one named ``local`` or ``device`` is never read as that backend), spelled in the
    only characters Desktop draws there (``BACKEND_NAME`` in its ``store/prompts.ts``; it drops anything else).
    Every other backend keeps its own name. The description names a machine for the surfaces that show it."""
    worker = _remote_worker(env_type)
    if worker is not None:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", worker).strip("-")
        return (f"{slug}-remote-worker" if slug else "remote-worker",
                f"[machine: {worker or 'a remote worker'}] {description}")
    # health: allow PLC0415 -- breaks circular import with tools.terminal_tool
    from tools.user_device.binding import current_machine_id
    machine_id = current_machine_id()
    return env_type, f"[machine: {machine_id}] {description}" if machine_id else description


def boundary_facts(env_type: str, config: dict | None = None, *, has_host_access: bool = False,
                   live: str | None = None) -> dict:
    """The facts an approval card shows about where *env_type* runs (see the module docstring).
    *config* None means the terminal configuration could not be read (a container's files and
    network are then unknown); *live* is the availability the caller just checked."""
    pinned = _availability_override.get() or live
    if env_type == "device":
        # The caller checks the route live (gate._boundary_for, the terminal batch); without a
        # check this is only reached through tools.user_device.dispatch, which refused otherwise.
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
        facts.update(availability=pinned or "configured", **_docker_facts(config, has_host_access))
    elif env_type == "ssh":
        facts.update(availability=pinned or "configured",
                     mounts={"scope": "host", "source": "configured"},
                     network={"policy": "unknown", "source": "unknown"})
    else:
        # Remote sandboxes and plugin backends: Hermes does not read their mounts or egress rules.
        facts.update(availability=pinned or ("configured" if env_type in _REMOTE_SANDBOX else "unknown"),
                     mounts=dict(_UNKNOWN_MOUNTS), network=dict(_UNKNOWN_NETWORK))
    return facts


def card_boundary(env_type: str, has_host_access: bool) -> dict:
    """An approval card's boundary facts (``approval/gate.py``); the terminal config is read only where it
    holds them (containers), and a user-device route is checked live (the dispatch's own check can be
    minutes old by now)."""
    if env_type == "device":
        return boundary_facts(env_type, live=_device_availability())
    config = None
    if env_type == "docker":
        # health: allow PLC0415 -- tools.terminal_tool imports approval.gate at module scope
        from tools.terminal_tool import _get_env_config
        try:
            config = _get_env_config()
        except (ValueError, OSError):  # a bad config makes the listed facts unknown, never blocks the card
            logger.debug("approval: terminal config unreadable for boundary facts", exc_info=True)
    return boundary_facts(env_type, config, has_host_access=has_host_access)


def _device_availability() -> str:
    """``verified`` while the route of the ``device="user"`` call being guarded is connected and on,
    ``unavailable`` once it dropped or was withdrawn, ``unknown`` outside such a call."""
    # health: allow PLC0415 -- tools.user_device pulls in the tool registry; read only for a device card
    from tools.user_device.routes import current_call
    held = current_call.get()
    route = held.route if held is not None else None
    if route is None:
        return "unknown"
    return "verified" if not route.withdrawn and route.connected() else "unavailable"
