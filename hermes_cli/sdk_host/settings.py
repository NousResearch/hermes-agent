"""Shared read path for legacy PluginContext and SDK settings services."""

from __future__ import annotations

from typing import Any


def read_setting(facade: Any, plugin_id: str, segments: tuple[str, ...], default: Any) -> Any:
    """Only an absent setting falls back to legacy config; null and false are values."""
    entry = facade._plugin_settings_entry(facade.load_config_readonly() or {}, plugin_id)
    if entry is None:
        return default
    value = facade._nested_plugin_value(entry.get("settings"), segments, facade._UNSET)
    if value is not facade._UNSET:
        return value
    return facade._nested_plugin_value(entry.get("config"), segments, default)
