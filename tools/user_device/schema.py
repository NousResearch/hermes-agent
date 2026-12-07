"""The per-agent ``device`` parameter on copies of the cached tool definitions.

``tools.schemas.get_tool_definitions`` is process-cached and its rewriters are process-wide, so the
parameter is applied per agent where it assembles ``agent.tools`` (``tools.toolsets.agent_tool_surface``
and the pin restore of ``agent.tool_snapshot``), on copies. Idempotent: an agent without a device
gets the property removed (a pin written while one was declared), an agent with one gets exactly
the bytes it had (a pin written for the same device restores unchanged).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from tools.user_device.descriptor import DEVICE_TOOL_NAMES, agent_host_summary, agent_user_device, device_tool_names


def device_property(descriptor: Mapping[str, Any]) -> dict:
    return {
        "type": "string",
        "enum": ["agent", "user"],
        "description": (
            f"Which computer to act on. \"agent\" (default): the machine you run on ({agent_host_summary()}). "
            f"\"user\": the user's own computer ({descriptor.get('os_version') or descriptor.get('os')}, via the "
            "Hermes Desktop app; see \"User's computer\" in the system prompt)."),
    }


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


def apply_device_parameter(agent: Any, tools: list[dict]) -> list[dict]:
    """*tools* with ``device`` set on the device-capable tools of *agent*'s device (or removed)."""
    device = agent_user_device(agent)
    offered = set(device_tool_names(device))
    prop = device_property(device) if device else None
    out = []
    for tool in tools:
        name = (tool.get("function") or {}).get("name")
        if name in offered:
            out.append(_with_device(tool, prop))
        elif name in DEVICE_TOOL_NAMES or name == "computer_use":
            out.append(_with_device(tool, None))
        else:
            out.append(tool)
    return out
