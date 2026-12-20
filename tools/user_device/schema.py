"""The per-agent ``device`` parameter on copies of the cached tool definitions.

``tools.schemas.get_tool_definitions`` is process-cached and its rewriters are process-wide, so the
parameter is applied per agent where it assembles ``agent.tools`` (``tools.toolsets.agent_tool_surface``
and the pin restore of ``agent.tool_snapshot``), on copies. Idempotent: an agent without a device
gets the property removed (a pin written while one was declared), an agent with one gets exactly
the bytes it had (a pin written for the same device restores unchanged).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from hermes_cli.gateway_connections_normalize import RESERVED_DEVICE_NAMES
from tools.registry import registry

from tools.user_device.descriptor import (
    DEVICE_TOOL_NAMES, agent_host_summary, agent_placed_remote, agent_user_device, device_tool_names)
from tools.user_device.machines import agent_machines, machine_target

_DEVICE_SCOPED_TOOLS = frozenset((*DEVICE_TOOL_NAMES, "computer_use"))


def is_ssh_machine(machine: Mapping[str, Any]) -> bool:
    """True for saved SSH machines (whose dicts omit ``kind`` or set ``kind="ssh"``)."""
    return (machine.get("kind") or "ssh") == "ssh"


def _allows_cua(machine: Mapping[str, Any]) -> bool:
    return not is_ssh_machine(machine) and bool(machine.get("allow_cua") or machine.get("computer_use"))


def agent_named_devices(agent: Any) -> tuple[dict[str, Any], ...]:
    """Plugin-registered named devices *agent* was built with, pinned on first read."""
    if "agent_named_devices" not in getattr(agent, "__dict__", {}):
        from agent.placement_registry import (  # health: allow PLC0415 -- avoids cycle with agent.placement_registry
            list_registered_named_devices,
        )

        devices: list[dict[str, Any]] = []
        seen: set[str] = {str(m.get("id") or "") for m in agent_machines(agent)} | set(RESERVED_DEVICE_NAMES)
        for entry in list_registered_named_devices():
            if not isinstance(entry, Mapping):
                continue
            mid = str(entry.get("id") or "").strip()
            if not mid or mid in seen or any(ord(c) < 32 or ord(c) == 127 for c in mid):
                continue
            seen.add(mid)
            allow_cua = bool(entry.get("allow_cua") or entry.get("computer_use"))
            raw_kind = str(entry.get("kind") or "worker").strip().lower()
            kind = "worker" if not raw_kind or raw_kind == "ssh" else raw_kind
            devices.append({
                "id": mid,
                "label": " ".join(str(entry.get("label") or mid).split()) or mid,
                "summary": " ".join(str(entry.get("summary") or "").split()),
                "allow_cua": allow_cua,
                "computer_use": allow_cua,
                "kind": kind,
            })
        pinned = tuple(devices)
        try:
            agent.agent_named_devices = pinned
        except AttributeError:
            return pinned
    raw = getattr(agent, "agent_named_devices", ())
    return tuple(raw) if isinstance(raw, (list, tuple)) else ()


def agent_all_machines(agent: Any) -> tuple[Mapping[str, Any], ...]:
    """Pinned SSH machines merged with non-colliding plugin-registered named devices."""
    ssh = agent_machines(agent)
    taken = {str(m.get("id") or "") for m in ssh} | set(RESERVED_DEVICE_NAMES)
    named = tuple(d for d in agent_named_devices(agent) if str(d.get("id") or "") not in taken)
    return (*ssh, *named)


def device_property(
    descriptor: Optional[Mapping[str, Any]],
    machines: tuple[Mapping[str, Any], ...] = (),
    *,
    agent_side: bool = True,
) -> dict:
    agent = (f"\"agent\" (default): the machine you run on ({agent_host_summary()})" if agent_side else
             "\"agent\" (default) does not work for this tool here: the machine you run on has no computer-use driver")
    enum = ["agent"]
    parts = [f"Which computer to act on. {agent}."]
    if descriptor:
        enum.append("user")
        parts.append(
            f"\"user\": the user's own computer ({descriptor.get('os_version') or descriptor.get('os')}, via the "
            "Hermes Desktop app; see \"User's computer\" in the system prompt).")
    for machine in machines:
        mid = str(machine["id"])
        enum.append(mid)
        label = machine.get("label") or mid
        if is_ssh_machine(machine):
            parts.append(f"\"{mid}\": {label} ({machine_target(machine)}, over SSH).")
        else:
            summary = str(machine.get("summary") or "").strip()
            detail = f"{summary}, remote worker" if summary else "remote worker"
            parts.append(f"\"{mid}\": {label} ({detail}).")
    return {"type": "string", "enum": enum, "description": " ".join(parts)}


def _props(tool: dict) -> dict:
    return ((tool.get("function") or {}).get("parameters") or {}).get("properties") or {}


def _with_device(tool: dict, prop: Optional[dict]) -> dict:
    function = tool.get("function") or {}
    params = function.get("parameters") or {}
    properties = params.get("properties") or {}
    if prop is None and "device" not in properties:
        return tool
    if prop is not None and properties.get("device") == prop:
        return tool
    new_properties = {k: v for k, v in properties.items() if k != "device"}
    if prop is not None:
        new_properties["device"] = prop
    return {**tool, "function": {**function, "parameters": {**params, "properties": new_properties}}}


def apply_device_parameter(agent: Any, tools: list[dict], selected: Optional[Callable[[], set]] = None) -> list[dict]:
    """*tools* with ``device`` set on the device-capable tools of *agent*'s user device, enabled SSH
    machines, and plugin-registered named devices (or removed). With *selected* (the agent's toolset
    selection before availability checks), ``computer_use`` is added for a user device or named worker
    that allows it when this machine's own check left it out."""
    if agent_placed_remote(agent):
        return [
            _with_device(tool, None) if (tool.get("function") or {}).get("name") in _DEVICE_SCOPED_TOOLS else tool
            for tool in tools
        ]
    device = agent_user_device(agent)
    machines = agent_all_machines(agent)
    offered_user = set(device_tool_names(device))
    offered_base = set(DEVICE_TOOL_NAMES) if (device or machines) else set()
    base_prop = device_property(device, machines) if (device or machines) else None
    cua_device = device if (device and "computer_use" in offered_user) else None
    cua_machines = tuple(m for m in machines if _allows_cua(m))
    cua_prop = device_property(cua_device, cua_machines) if (cua_device or cua_machines) else None
    cua_device_only = device_property(cua_device, cua_machines, agent_side=False) if cua_prop is not None else None
    names = {(tool.get("function") or {}).get("name") for tool in tools}
    if (cua_device_only is not None and "computer_use" not in names and selected is not None
            and "computer_use" in selected() and (schema := registry.get_schema("computer_use"))):
        tools = [*tools, _with_device({"type": "function", "function": dict(schema)}, cua_device_only)]
    out = []
    for tool in tools:
        name = (tool.get("function") or {}).get("name")
        if name == "computer_use":
            if cua_prop is not None:
                device_only = _props(tool).get("device") == cua_device_only
                out.append(tool if device_only else _with_device(tool, cua_prop))
            else:
                out.append(_with_device(tool, None))
        elif name in offered_base:
            out.append(_with_device(tool, base_prop))
        elif name in DEVICE_TOOL_NAMES:
            out.append(_with_device(tool, None))
        else:
            out.append(tool)
    return out
