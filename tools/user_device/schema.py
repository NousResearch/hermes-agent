"""The per-agent ``device`` parameter on copies of the cached tool definitions.

``tools.schemas.get_tool_definitions`` is process-cached and its rewriters are process-wide, so the
parameter is applied per agent where it assembles ``agent.tools`` (``tools.toolsets.agent_tool_surface``
and the pin restore of ``agent.tool_snapshot``), on copies. Idempotent: an agent without a device
gets the property removed (a pin written while one was declared), an agent with one gets exactly
the bytes it had (a pin written for the same device restores unchanged).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from hermes_cli.machine_facts import os_name
from tools.registry import registry

from tools.user_device.descriptor import DEVICE_TOOL_NAMES, agent_user_device, device_tool_names
from tools.user_device.machines import agent_machines, machine_target


def device_property(
    descriptor: Optional[Mapping[str, Any]],
    machines: tuple[Mapping[str, Any], ...] = (),
    *,
    agent_side: bool = True,
) -> dict:
    agent = ("\"agent\" (default): the machine you run on" if agent_side else
             "\"agent\" (default) does not work for this tool here: the machine you run on has no computer-use driver")
    enum = ["agent"]
    parts = [f"Which computer to act on. {agent}."]
    if descriptor:
        enum.append("user")
        parts.append(
            f"\"user\": the user's own computer ({os_name(str(descriptor.get('os') or ''))}). "
            "See \"User's computer\" in the system prompt.")
    for machine in machines:
        mid = str(machine["id"])
        enum.append(mid)
        parts.append(f"\"{mid}\": {machine.get('label') or mid} ({machine_target(machine)}, over SSH).")
    return {"type": "string", "enum": enum, "description": " ".join(parts)}


def _props(tool: dict) -> dict:
    return ((tool.get("function") or {}).get("parameters") or {}).get("properties") or {}


def is_device_computer_use(tool: dict) -> bool:
    """Desktop can supply this tool outright even when the host has no driver."""
    return (tool.get("function") or {}).get("name") == "computer_use" and "device" in _props(tool)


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


def apply_device_parameter(agent: Any, tools: list[dict], selected: Optional[Callable[[], set]] = None,
                           *, fresh: Optional[Mapping[str, dict]] = None) -> list[dict]:
    """*tools* with ``device`` set on the device-capable tools of *agent*'s user device and enabled SSH
    machines (or removed). With *selected* (the agent's toolset selection before availability checks),
    ``computer_use`` is added for a user device that has it when this machine's own check left it out:
    it then works only with device="user"."""
    device = agent_user_device(agent)
    machines = agent_machines(agent)
    offered_user = set(device_tool_names(device))
    offered_base = set(DEVICE_TOOL_NAMES) if (device or machines) else set()
    base_prop = device_property(device, machines) if (device or machines) else None
    cua_prop = device_property(device) if (device and "computer_use" in offered_user) else None
    names = {(tool.get("function") or {}).get("name") for tool in tools}
    if (device and "computer_use" in offered_user and "computer_use" not in names and selected is not None
            and "computer_use" in selected() and (schema := registry.get_schema("computer_use"))):
        tools = [*tools, _with_device({"type": "function", "function": dict(schema)},
                                      device_property(device, agent_side=False))]
    out = []
    for tool in tools:
        name = (tool.get("function") or {}).get("name")
        if name == "computer_use":
            prop = cua_prop
            if prop is not None:
                # Keep either current variant byte-for-byte. For an older description,
                # the fresh definition knows whether this host has a driver.
                pinned = _props(tool).get("device")
                if pinned in (prop, device_property(device, agent_side=False)):
                    prop = pinned
                elif fresh is not None and name in fresh:
                    prop = _props(fresh[name]).get("device", prop)
            out.append(_with_device(tool, prop))
        elif name in offered_base:
            out.append(_with_device(tool, base_prop))
        elif name in DEVICE_TOOL_NAMES:
            out.append(_with_device(tool, None))
        else:
            out.append(tool)
    return out
