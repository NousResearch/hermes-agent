"""A plugin that imports nothing from Hermes but ``hermes_sdk``."""

from typing import Literal

import hermes_sdk as hermes

plugin = hermes.Plugin("sdk-units")
sessions: list[str] = []

_TO_METRES = {"m": 1.0, "km": 1000.0, "ft": 0.3048}


@plugin.tool(toolset="units")
def convert_length(value: float, from_unit: Literal["m", "km", "ft"], to_unit: Literal["m", "km", "ft"] = "m") -> dict:
    """Convert a length between metres, kilometres and feet.

    Args:
        value: The length to convert.
        from_unit: The unit of ``value``.
        to_unit: The unit to return.
    """
    if value < 0:
        raise hermes.ToolError("a length cannot be negative")
    return {"value": value * _TO_METRES[from_unit] / _TO_METRES[to_unit], "unit": to_unit}


@plugin.hook("on_session_start")
def remember(session_id: str) -> None:
    sessions.append(session_id)


@plugin.command("units", description="List the units convert_length knows")
def list_units(raw_args: str) -> str:
    return ", ".join(_TO_METRES)


register = plugin.register
