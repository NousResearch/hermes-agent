"""Fields plugins add to access groups (``gateway.access_groups``, ``fields: {<plugin id>: {...}}``).

A plugin registers a schema in ``register(ctx)`` (``ctx.register_access_fields``); a group's
values in that plugin's namespace are passed on only when a schema is registered and every value
is valid. Types: ``str``, ``int``, ``float``, ``bool``, ``list`` (of text) and ``env_name`` (the
NAME of a variable in the serving profile's ``.env``; Hermes never reads its value). At most
:data:`MAX_FIELDS` fields per plugin, text up to :data:`MAX_TEXT` characters, lists up to
:data:`MAX_LIST` items of :data:`MAX_LIST_ITEM` characters. The namespace is the plugin id; for a
memory provider the name ``memory.provider`` selects it by, registered only while it is the
home's active provider.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

FIELD_TYPES = frozenset({"str", "int", "float", "bool", "list", "env_name"})
MAX_FIELDS = 16
MAX_TEXT = 512
MAX_LIST = 64
MAX_LIST_ITEM = 256
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


@dataclass(frozen=True)
class FieldSpec:
    """One registered field. A registration's ``description`` and ``default`` are checked, not kept:
    Hermes neither shows them nor applies a default."""

    type: str


def register(plugin_id: str, schema: Mapping[str, Mapping[str, Any]]) -> None:
    """Register *plugin_id*'s field schema (``{name: {type, description?, default?}}``). A provider is
    loaded more than once per process: registering the same schema again changes nothing and logs
    nothing; a different one is merged where the types agree, else the first stays (WARNING).
    Raises ``ValueError`` for an invalid schema."""
    raise NotImplementedError("access group fields are not available")


def unregister(plugin_id: str) -> None:
    """Drop *plugin_id*'s schema (plugin unloaded)."""


def schema_for(plugin_id: str, *, home: Any = None) -> Optional[Mapping[str, FieldSpec]]:
    """*plugin_id*'s registered schema, or ``None``; with *home*, only what the plugin registered
    from that home."""
    return None


def generation() -> int:
    """A number that changes whenever a schema is registered or dropped (cache keys)."""
    return 0


def validate(plugin_id: str, values: Any, *, home: Any = None) -> tuple[str, ...]:
    """Problems of *values* against *plugin_id*'s schema (*home*: as registered from that home), one
    line each, naming fields, never values; ``()`` = valid. No registered schema is a problem."""
    return (f"{plugin_id}: no field schema is registered",)


def valid_namespaces(fields: Any, *, home: Any = None) -> dict[str, dict[str, Any]]:
    """The namespaces of a group's ``fields`` that are passed on: registered schema (*home*: from that
    home), valid values; only values set in the group, never schema defaults."""
    return {}
