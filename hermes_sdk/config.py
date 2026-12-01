"""Read the active profile's merged ``config.yaml``. Plugins read it; they never write core config.

A plugin's own settings live under ``plugins.entries.<plugin id>.settings``: read them with
``Plugin.setting`` and write them with ``Plugin.context.set_config``.
"""

from __future__ import annotations

from typing import Any, Mapping

from hermes_cli.config import load_config_readonly

__all__ = ["get", "read"]

_MISSING = object()


def read() -> Mapping[str, Any]:
    """The merged config (defaults, ``config.yaml``, managed overlay). Read-only: never mutate it."""
    return load_config_readonly()


def get(path: str, default: Any = None) -> Any:
    """One value by dotted path, ``get("tts.provider")``, or ``default`` when any segment is missing."""
    node: Any = load_config_readonly()
    for segment in path.split("."):
        node = node.get(segment, _MISSING) if isinstance(node, Mapping) else _MISSING
        if node is _MISSING:
            return default
    return node
