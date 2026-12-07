"""Fields plugins add to access groups (``gateway.access_groups``, ``fields: {<plugin id>: {...}}``).

A plugin registers a schema in ``register(ctx)`` (``ctx.register_access_fields``); a group's
values in that plugin's namespace are passed on only when a schema is registered and every value
is valid. Types: ``str``, ``int``, ``float``, ``bool``, ``list`` (of text) and ``env_name`` (the
NAME of a variable in the serving profile's ``.env``; Hermes never reads its value). At most
:data:`MAX_FIELDS` fields per plugin, text up to :data:`MAX_TEXT` characters, lists up to
:data:`MAX_LIST` items of :data:`MAX_LIST_ITEM` characters. The namespace is the plugin id; for a
memory provider the name ``memory.provider`` selects it by, registered only while it is the
home's active provider.

The registry is process-wide; each registration names a *holder* (the home of the plugin manager
that loaded the plugin). The process-wide schema merges every holder's (the first registered stays
where types clash) and lives while a holder does, so one profile unloading a plugin does not take the
fields from another. Asked with ``home=``, the functions answer from that home's own registration
only: a profile whose installed plugin registered no fields has none, whatever another profile loads.
"""

from __future__ import annotations

import copy
import logging
import math
import re
import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Hashable, Mapping, Optional

logger = logging.getLogger(__name__)

FIELD_TYPES = frozenset({"str", "int", "float", "bool", "list", "env_name"})
MAX_FIELDS = 16
MAX_TEXT = 512
MAX_LIST = 64
MAX_LIST_ITEM = 256
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
# A field name is what ``<plugin>.<name>=<value>`` spells, so it carries no dot, "=" or space.
FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SPEC_KEYS = frozenset({"type", "description", "default"})


@dataclass(frozen=True)
class FieldSpec:
    """One registered field. A registration's ``description`` and ``default`` are checked, not kept:
    Hermes neither shows them nor applies a default."""

    type: str


_lock = threading.Lock()
_schemas: dict[str, Mapping[str, FieldSpec]] = {}  # plugin id -> merged schema of every holder
_holders: dict[str, dict[Hashable, Mapping[str, FieldSpec]]] = {}  # plugin id -> holder -> its schema, in order
_generation = 0


def _value_problem(kind: str, value: Any) -> Optional[str]:
    """Why *value* is not a valid *kind* value, never quoting it; ``None`` when it is valid."""
    if kind == "bool":
        return None if isinstance(value, bool) else "expected true or false"
    if kind == "int":
        return None if isinstance(value, int) and not isinstance(value, bool) else "expected a whole number"
    if kind == "float":
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return None if number and math.isfinite(value) else "expected a number"
    if kind == "env_name":
        ok = isinstance(value, str) and ENV_NAME.fullmatch(value)
        return None if ok else "expected the name of a .env variable (A-Z, 0-9, _; up to 64 characters)"
    if kind == "str":
        if not isinstance(value, str):
            return "expected text"
        return None if len(value) <= MAX_TEXT else f"longer than {MAX_TEXT} characters"
    if not isinstance(value, (list, tuple)):  # "list"
        return "expected a list of text"
    if len(value) > MAX_LIST:
        return f"more than {MAX_LIST} items"
    if not all(isinstance(item, str) and len(item) <= MAX_LIST_ITEM for item in value):
        return f"every item must be text of up to {MAX_LIST_ITEM} characters"
    return None


def _parse_schema(plugin_id: str, schema: Any) -> dict[str, FieldSpec]:
    """``{name: FieldSpec}`` from a registration, or ``ValueError`` naming the first problem."""
    if not isinstance(plugin_id, str) or not plugin_id.strip():
        raise ValueError("access group fields need the plugin id they belong to")
    if not isinstance(schema, Mapping) or not schema:
        raise ValueError(f"access group fields of {plugin_id}: expected a mapping of field names to specs")
    if len(schema) > MAX_FIELDS:
        raise ValueError(f"access group fields of {plugin_id}: more than {MAX_FIELDS} fields")
    specs: dict[str, FieldSpec] = {}
    for name, raw in schema.items():
        where = f"access group field {plugin_id}.{name}"
        if not isinstance(name, str) or not FIELD_NAME.fullmatch(name):
            raise ValueError(f"{where}: names are lowercase letters, digits and _, starting with a letter")
        kind = raw.get("type") if isinstance(raw, Mapping) else None
        if not isinstance(kind, str) or kind not in FIELD_TYPES or set(raw) - _SPEC_KEYS:
            raise ValueError(f"{where}: expected {{type, description?, default?}} with type one of "
                             f"{', '.join(sorted(FIELD_TYPES))}")
        description = raw.get("description", "")
        if not isinstance(description, str) or len(description) > MAX_TEXT:
            raise ValueError(f"{where}: description must be text of up to {MAX_TEXT} characters")
        default = raw.get("default")
        if default is not None and _value_problem(kind, default):
            raise ValueError(f"{where}: default is not a valid {kind}")
        specs[name] = FieldSpec(type=kind)
    return specs


def _merge(current: Optional[Mapping[str, FieldSpec]], specs: Mapping[str, FieldSpec]
           ) -> tuple[Mapping[str, FieldSpec], Optional[str]]:
    """*specs* added to *current* (fields it lacks) when shared fields keep their types and the whole
    stays within :data:`MAX_FIELDS`; else *current* and why not."""
    if current is None:
        return MappingProxyType(dict(specs)), None
    clashes = sorted(name for name in specs.keys() & current.keys() if specs[name].type != current[name].type)
    added = {name: spec for name, spec in specs.items() if name not in current}
    if clashes or len(current) + len(added) > MAX_FIELDS:
        return current, f"changes the type of {', '.join(clashes)}" if clashes else f"exceeds {MAX_FIELDS} fields"
    return (MappingProxyType({**current, **added}) if added else current), None


def _holder(home: Any) -> Hashable:
    from hermes_constants import hermes_home_key
    return hermes_home_key(home)


def _refresh(plugin_id: str) -> Optional[tuple[Hashable, str]]:
    """Rebuild *plugin_id*'s merged schema from its holders, in registration order; the first holder
    whose schema could not merge, and why. Caller holds ``_lock``."""
    global _generation
    merged: Optional[Mapping[str, FieldSpec]] = None
    refused = None
    for holder, specs in _holders.get(plugin_id, {}).items():
        merged, why = _merge(merged, specs)
        if why and refused is None:
            refused = (holder, why)
    if merged is None:
        _holders.pop(plugin_id, None)
        changed = _schemas.pop(plugin_id, None) is not None
    else:
        changed = dict(_schemas.get(plugin_id) or {}) != dict(merged)
        _schemas[plugin_id] = merged
    if changed:
        _generation += 1
    return refused


def register(plugin_id: str, schema: Mapping[str, Mapping[str, Any]], *, holder: Hashable = None) -> None:
    """Register *plugin_id*'s field schema (``{name: {type, description?, default?}}``) for *holder*.
    A provider is loaded more than once per process: registering the same schema again changes
    nothing and logs nothing; a different one is merged where the types agree, else the first stays
    (WARNING). Raises ``ValueError`` for an invalid schema."""
    specs = _parse_schema(plugin_id, schema)
    with _lock:
        holders = _holders.setdefault(plugin_id, {})
        before = holders.get(holder)
        own, why = _merge(before, specs)
        holders[holder] = own
        refused = _refresh(plugin_id)
    if why is None and own is not before and refused is not None and refused[0] == holder:
        why = refused[1]
    if why:
        logger.warning("Access group fields of %s: another registration %s; the first one stays", plugin_id, why)


def unregister(plugin_id: str, *, holder: Hashable = None) -> None:
    """Drop *holder*'s registration of *plugin_id*'s schema (plugin unloaded); the merged schema is
    rebuilt from the holders left, and goes with the last one."""
    with _lock:
        if _holders.get(plugin_id, {}).pop(holder, None) is not None:
            _refresh(plugin_id)


def schema_for(plugin_id: str, *, home: Any = None) -> Optional[Mapping[str, FieldSpec]]:
    """*plugin_id*'s registered schema, or ``None``; with *home*, only what the plugin registered
    from that home."""
    with _lock:
        if home is None:
            return _schemas.get(plugin_id)
        return _holders.get(plugin_id, {}).get(_holder(home))


def generation() -> int:
    """A number that changes whenever a schema is registered or dropped (cache keys)."""
    return _generation


def validate(plugin_id: str, values: Any, *, home: Any = None) -> tuple[str, ...]:
    """Problems of *values* against *plugin_id*'s schema (*home*: as registered from that home), one
    line each, naming fields, never values; ``()`` = valid. No registered schema is a problem."""
    schema = schema_for(plugin_id, home=home)
    if schema is None:
        return (f"{plugin_id}: no field schema is registered",)
    if not isinstance(values, Mapping):
        return (f"{plugin_id}: expected a mapping of field names to values",)
    problems = []
    for name, value in values.items():
        spec = schema.get(name) if isinstance(name, str) else None
        problem = "not a registered field" if spec is None else _value_problem(spec.type, value)
        if problem:
            problems.append(f"{plugin_id}.{str(name)[:64]}: {problem}")
    return tuple(problems)


def valid_namespaces(fields: Any, *, home: Any = None) -> dict[str, dict[str, Any]]:
    """The namespaces of a group's ``fields`` that are passed on: registered schema (*home*: from that
    home), valid values; only values set in the group, never schema defaults. A fresh copy on every
    call, so whoever receives it cannot change the group or what another plugin is given."""
    if not isinstance(fields, Mapping):
        return {}
    return {plugin_id: copy.deepcopy(dict(values)) for plugin_id, values in fields.items()
            if isinstance(plugin_id, str) and not validate(plugin_id, values, home=home)}
