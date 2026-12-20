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

from hermes_platform.host.summary import os_label
from terminal_backends.config import _tenv

# Tools whose schema gains ``device`` and whose ``device="user"`` call runs on the user's computer.
DEVICE_TOOL_NAMES = ("terminal", "read_file", "write_file", "patch", "search_files")

# What the agent's tools and prompt are built from; a change of any of these rebuilds the agent.
_FINGERPRINT_FIELDS = ("device_id", "os", "os_version", "arch", "hostname", "username", "home", "shell",
                       "shell_available", "cwd", "computer_use")

_build_device: contextvars.ContextVar[Optional[Mapping[str, Any]]] = contextvars.ContextVar(
    "user_device_build", default=None)
_build_placement: contextvars.ContextVar[Any] = contextvars.ContextVar("placement_build", default=None)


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


@contextlib.contextmanager
def placement_build_scope(plan: Any) -> Iterator[None]:
    """Hand a placed child's *plan* to the agent built inside the block, whose first tool build already
    leaves out ``device`` (:func:`agent_placed_remote`). ``None`` builds an ordinary agent."""
    token = _build_placement.set(plan)
    try:
        yield
    finally:
        _build_placement.reset(token)


def agent_placed_remote(agent: Any) -> bool:
    """Whether *agent* runs on a remote target it was placed on, pinned from the build scope on first read."""
    if (plan := _build_placement.get()) is not None and "_placement_plan" not in getattr(agent, "__dict__", {}):
        agent._placement_plan = plan
    return getattr(getattr(agent, "_placement_plan", None), "is_remote", False) is True


def agent_host_summary() -> str:
    """The machine the agent's own tools act on, in a few words: this host's OS for the local
    terminal backend, else the backend (a sandbox is not the gateway host)."""
    backend = (_tenv("TERMINAL_ENV", "local") or "local").strip().lower()
    if backend != "local":
        return f"the {backend} terminal backend"
    return os_label()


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


def remote_device_name(args: Any) -> Optional[str]:
    """Return the trimmed non-agent device name from tool *args*, or None for local/agent calls."""
    if not isinstance(args, Mapping):
        return None
    device = args.get("device")
    if not isinstance(device, str):
        return None
    cleaned = device.strip()
    return cleaned if cleaned and cleaned != "agent" else None
