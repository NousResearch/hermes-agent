"""The Hermes plugin SDK: the one import path plugins build on.

```python
import hermes_sdk as hermes

plugin = hermes.Plugin("unit-converter")

@plugin.tool(toolset="units")
def convert(value: float, from_unit: str, to_unit: str) -> dict:
    '''Convert a value between units.'''
    ...

register = plugin.register
```

Modules, each loaded on first attribute access so ``import hermes_sdk`` stays cheap:

- ``plugin``: ``Plugin`` with the ``tool``, ``hook``, ``command``, ``provide`` and ``on_load`` decorators.
- ``schema``: the tool JSON schema built from a function's type hints and docstring.
- ``hooks``: ``HookName``, every lifecycle event as a ``Literal``.
- ``paths``: the active profile's home and the plugin's data directory and database.
- ``secrets``: credentials for the active profile.
- ``config``: read-only merged ``config.yaml``.
- ``providers``: base classes for memory, web search, TTS, image and video generation, and the rest.
- ``platforms``: the messaging adapter base and its event types.
- ``experimental``: surfaces that may still change shape.

Everything a plugin imports from Hermes comes from here. Core modules move freely behind it: when one
does, this package changes and plugins do not.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from hermes_sdk.hooks import HookName
from hermes_sdk.plugin import Context, Plugin, ToolError

if TYPE_CHECKING:
    from hermes_sdk import config, experimental, paths, platforms, providers, schema, secrets

__all__ = [
    "Context",
    "HookName",
    "Plugin",
    "ToolError",
    "config",
    "experimental",
    "paths",
    "platforms",
    "providers",
    "schema",
    "secrets",
]

# PEP 562: ``providers`` and ``platforms`` import the agent and gateway packages, which a plugin that
# only declares tools never needs at load.
_SUBMODULES = frozenset({"config", "experimental", "paths", "platforms", "providers", "schema", "secrets"})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"hermes_sdk.{name}")
    raise AttributeError(f"module 'hermes_sdk' has no attribute {name!r}")
