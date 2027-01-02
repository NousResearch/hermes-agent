"""The declared device as the agent sees it: fingerprint, build scope, tool names.

The descriptor is the plain dict the Desktop declared (validated by the wire contract before it is
recorded). ``mode`` is deliberately outside the fingerprint: Ask ↔ Always is enforced by the app on
every action, so it must not rebuild the agent or its cached prompt.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
from typing import Any, Iterator, Mapping, Optional

from hermes_cli.machine_facts import hardware_summary, os_name, this_host_facts
from terminal_backends.config import _tenv

# Tools whose schema gains ``device`` and whose ``device="user"`` call runs on the user's computer.
DEVICE_TOOL_NAMES = ("terminal", "read_file", "write_file", "patch", "search_files")

# What the agent's tools and prompt are built from; a change of any of these rebuilds the agent. ``hardware``
# is left out: it is shown to new chats and must not rebuild a running one.
_FINGERPRINT_FIELDS = ("device_id", "os", "arch", "hostname", "username", "home", "shell",
                       "shell_available", "cwd", "computer_use")

_build_device: contextvars.ContextVar[Optional[Mapping[str, Any]]] = contextvars.ContextVar(
    "user_device_build", default=None)


def device_fingerprint(descriptor: Optional[Mapping[str, Any]]) -> str:
    """Stable digest of the fields the agent is built from; ``""`` without a device."""
    if not descriptor:
        return ""
    blob = json.dumps([descriptor.get(name) for name in _FINGERPRINT_FIELDS], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def device_tool_names(descriptor: Optional[Mapping[str, Any]]) -> tuple[str, ...]:
    """The tools a ``device`` parameter is offered on for *descriptor* (none without a device);
    ``computer_use`` only when the app found cua-driver on that computer."""
    if not descriptor:
        return ()
    return (*DEVICE_TOOL_NAMES, "computer_use") if descriptor.get("computer_use") else DEVICE_TOOL_NAMES


@contextlib.contextmanager
def user_device_build_scope(descriptor: Optional[Mapping[str, Any]]) -> Iterator[None]:
    """Hand *descriptor* to the agent built inside the block (its first tool build pins it as
    ``agent.user_device``; ``tools.toolsets.agent_tool_surface``)."""
    token = _build_device.set(dict(descriptor) if descriptor else None)
    try:
        yield
    finally:
        _build_device.reset(token)


def agent_host_summary() -> str:
    """The machine the agent's own tools act on: this host's OS and hardware for the local terminal
    backend, else the backend (a sandbox is not the gateway host)."""
    backend = (_tenv("TERMINAL_ENV", "local") or "local").strip().lower()
    if backend != "local":
        return f"the {backend} terminal backend"
    return hardware_summary(this_host_facts())


def device_summary(descriptor: Mapping[str, Any]) -> str:
    """The user's computer: OS, architecture and the hardware an app new enough to measure it declared."""
    return hardware_summary({**(descriptor.get("hardware") or {}), "os": os_name(str(descriptor.get("os") or "")),
                             "arch": descriptor.get("arch")})


def current_build_device() -> Optional[Mapping[str, Any]]:
    return _build_device.get()


def agent_user_device(agent: Any) -> Optional[Mapping[str, Any]]:
    """The device *agent* was built for, pinned from the build scope on first read."""
    if "user_device" not in getattr(agent, "__dict__", {}):
        try:
            agent.user_device = current_build_device()
        except AttributeError:  # a test double or slotted stand-in: no device
            return None
    device = getattr(agent, "user_device", None)
    return device if isinstance(device, Mapping) else None


def is_agent_device(device: Any) -> bool:
    """True when a call's ``device`` value means the agent's own machine: the default.

    ``device_dispatch`` drops such a key before the handler runs, so it is never part of the call.
    """
    return device in (None, "", "agent")


def remote_device_name(args: Any) -> Optional[str]:
    """Return the trimmed non-agent device name from tool *args*, or None for local/agent calls."""
    if not isinstance(args, Mapping):
        return None
    device = args.get("device")
    if not isinstance(device, str):
        return None
    cleaned = device.strip()
    return cleaned if cleaned and cleaned != "agent" else None
