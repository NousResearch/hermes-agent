"""Plugin-declared settings fields for the Desktop/TUI Plugins hub and ``hermes plugins config``
(#46600, #87934).

A ``plugin.yaml`` ``config_schema`` describes the keys under ``plugins.entries.<id>.settings``.
This module turns that schema into renderable form fields (type, current value, choices) and
writes edits back through :func:`hermes_cli.plugins_state.save_plugin_setting` — the same writer
``ctx.set_config`` uses, so the CLI, the plugin and the Desktop never disagree on where a
setting lives. Secrets are declared with ``type: secret`` and never touch ``config.yaml``: the
field carries the ``.env`` name (``env:`` or ``<PLUGIN>_<KEY>``) plus a presence flag, and the
client writes the value through the existing ``PUT /api/env`` credential route.
"""

from __future__ import annotations

import logging
import re
import secrets
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from hermes_cli.plugins_manifest import OBJECT_LIST_RESERVED_FIELD, object_list_spec_problems
from hermes_cli.plugins_state import _plugin_relative_segments, _plugin_settings_entry, save_plugin_setting

logger = logging.getLogger(__name__)

# manifest ``type`` → wire field type the renderer keys its component table on.
_FIELD_TYPES: dict[str, str] = {
    "str": "string", "string": "string",
    "int": "number", "integer": "number", "float": "number", "number": "number",
    "bool": "boolean", "boolean": "boolean",
    "list": "json", "array": "json", "dict": "json", "object": "json",
    "object_list": "object_list",
    "secret": "secret",
}
# wire field type → Python types a saved value must have (bool is excluded from number on purpose).
_VALUE_TYPES: dict[str, tuple] = {
    "string": (str,), "enum": (str,), "number": (int, float), "boolean": (bool,),
    "json": (list, dict), "object_list": (list,),
}
_ENV_NAME_CLEAN_RE = re.compile(r"[^A-Z0-9]+")
_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


def _manifest_config_schema(plugin_dir: Optional[Path]) -> Mapping[str, Mapping[str, Any]]:
    """``config_schema`` from ``<plugin_dir>/plugin.yaml``, or for a portable package from
    ``plugin.json`` ``extensions.com.nousresearch.hermes.config_schema`` (Agent Plugins v1 forbids
    unknown top-level fields, so Hermes-specific keys live in the vendor namespace); ``{}`` when
    absent or malformed (the loader already warned about malformed entries at load time)."""
    if plugin_dir is None:
        return {}
    manifest = Path(plugin_dir) / "plugin.yaml"
    try:
        if manifest.is_file():
            from utils import fast_safe_load
            data = fast_safe_load(manifest.read_text(encoding="utf-8-sig")) or {}
            raw = data.get("config_schema") if isinstance(data, Mapping) else None
        else:
            raw = _portable_config_schema(Path(plugin_dir))
    except Exception as exc:  # unreadable manifest: no settings surface, never a failed list
        logger.debug("plugin settings: cannot read the manifest in %s: %s", plugin_dir, exc)
        return {}
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, Mapping)}

def _portable_config_schema(plugin_dir: Path) -> Any:
    portable = plugin_dir / "plugin.json"
    if not portable.is_file():
        return None
    import json
    from hermes_cli.agent_plugins import manifest_config_schema
    return manifest_config_schema(json.loads(portable.read_text(encoding="utf-8-sig")))



def secret_env_name(plugin_id: str, key: str, spec: Mapping[str, Any]) -> str:
    """``.env`` variable a ``type: secret`` field is stored under: the manifest's ``env:`` or
    ``<PLUGIN_ID>_<KEY>`` upper-snaked (``image_gen/fal`` + ``api_key`` → ``IMAGE_GEN_FAL_API_KEY``)."""
    declared = str(spec.get("env") or "").strip()
    if declared:
        return declared
    return _ENV_NAME_CLEAN_RE.sub("_", f"{plugin_id}_{key}".upper()).strip("_")


def item_secret_env_prefix(plugin_id: str, key: str) -> str:
    """Normalized ``.env`` prefix for an ``object_list`` setting's per-item secret variables."""
    return _ENV_NAME_CLEAN_RE.sub("_", f"{plugin_id}_{key}".upper()).strip("_")


def item_secret_env_name(plugin_id: str, key: str, item_id: str, subkey: str) -> str:
    """``.env`` variable for one secret subfield inside an ``object_list`` entry.

    Keyed by the entry's stable ``id`` (never list index) so deleting or reordering entries cannot
    swap credentials between items.
    """
    prefix = item_secret_env_prefix(plugin_id, key)
    item_part = _ENV_NAME_CLEAN_RE.sub("_", item_id.upper()).strip("_")
    field_part = _ENV_NAME_CLEAN_RE.sub("_", subkey.upper()).strip("_")
    return f"{prefix}_{item_part}_{field_part}"


def _field_type(spec: Mapping[str, Any]) -> str:
    if spec.get("secret") is True:
        return "secret"
    kind = _FIELD_TYPES.get(str(spec.get("type") or "str").lower(), "string")
    choices = spec.get("choices", spec.get("enum"))
    if kind == "string" and isinstance(choices, list) and choices:
        return "enum"
    return kind


def portable_secret_env(manifest: Any) -> dict[str, bool]:
    """A `plugin.json` has no `requires_env`: the variables its `config_schema` secrets are stored under
    (:func:`secret_env_name`), reserved ones left out, each with whether any secret stored there is required."""
    from hermes_cli.plugins_context import _BLOCKED_SECRET_ENV_VARS
    from hermes_cli.plugins_manifest import manifest_key
    if not manifest.portable:
        return {}
    names: dict[str, bool] = {}
    for key, spec in manifest.config_schema.items():
        name = secret_env_name(manifest_key(manifest), key, spec)
        if _field_type(spec) == "secret" and name.upper() not in _BLOCKED_SECRET_ENV_VARS:
            names[name] = names.get(name, False) or spec.get("required") is True
    return names


def declared_env_names(manifest: Any) -> frozenset[str]:
    """Every env name a loaded manifest declares as its plugin's own: ``requires_env`` / ``optional_env``
    (a name, or a mapping with ``name``) and a portable package's secrets. Reserved names are left out."""
    from hermes_cli.plugins_context import _BLOCKED_SECRET_ENV_VARS
    entries = (e.get("name") if isinstance(e, dict) else e for e in (*manifest.requires_env, *manifest.optional_env))
    native = {name for name in entries
              if isinstance(name, str) and name and name.upper() not in _BLOCKED_SECRET_ENV_VARS}
    return frozenset(native | portable_secret_env(manifest).keys())


def _scalar_field_meta(key: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    kind = _field_type(spec)
    field: dict[str, Any] = {
        "key": key, "type": kind,
        "label": str(spec.get("label") or spec.get("title") or key),
        "description": str(spec.get("description") or ""),
        "required": bool(spec.get("required")),
    }
    if kind == "enum":
        field["choices"] = [str(c) for c in spec.get("choices", spec.get("enum"))]
    if kind != "secret" and "default" in spec:
        field["default"] = spec["default"]
    return field


def _object_list_field(
    plugin_id: str, key: str, spec: Mapping[str, Any], raw_items: Any, get_env_value: Any,
) -> dict[str, Any]:
    raw_fields = spec.get("fields")
    fields_map = {str(k): v for k, v in raw_fields.items() if isinstance(v, Mapping)} if isinstance(raw_fields, Mapping) else {}
    subfields = [_scalar_field_meta(fkey, fspec) for fkey, fspec in fields_map.items()]
    secret_keys = [fkey for fkey, fspec in fields_map.items() if _field_type(fspec) == "secret"]
    items_out: list[dict[str, Any]] = []
    item_secrets: dict[str, dict[str, dict[str, Any]]] = {}
    for idx, raw_item in enumerate(raw_items if isinstance(raw_items, list) else []):
        if not isinstance(raw_item, Mapping):
            continue
        raw_id = str(raw_item.get(OBJECT_LIST_RESERVED_FIELD) or "").strip()
        item_id = raw_id if _ITEM_ID_RE.fullmatch(raw_id) else f"item-{idx + 1}"
        entry: dict[str, Any] = {OBJECT_LIST_RESERVED_FIELD: item_id}
        for fkey, fspec in fields_map.items():
            if _field_type(fspec) == "secret":
                continue
            if fkey in raw_item:
                entry[fkey] = raw_item[fkey]
            elif "default" in fspec:
                entry[fkey] = fspec["default"]
        if secret_keys:
            secrets_meta: dict[str, dict[str, Any]] = {}
            for skey in secret_keys:
                env = item_secret_env_name(plugin_id, key, item_id, skey)
                secrets_meta[skey] = {"env": env, "has_value": bool(get_env_value(env))}
            item_secrets[item_id] = secrets_meta
        items_out.append(entry)
    field: dict[str, Any] = {
        "key": key, "type": "object_list",
        "label": str(spec.get("label") or spec.get("title") or key),
        "description": str(spec.get("description") or ""),
        "required": bool(spec.get("required")),
        "item_label": str(spec.get("item_label") or "Item").strip() or "Item",
        "env_prefix": item_secret_env_prefix(plugin_id, key),
        "fields": subfields,
        "value": items_out,
        "item_secrets": item_secrets,
    }
    max_items = spec.get("max_items")
    if isinstance(max_items, int) and not isinstance(max_items, bool) and max_items >= 1:
        field["max_items"] = max_items
    return field


def plugin_settings_fields(plugin_id: str, plugin_dir: Optional[Path]) -> list[dict[str, Any]]:
    """Renderable settings fields for one plugin: schema + the current value of each key.

    Secret fields never carry the value — only ``env`` (where it lives) and ``has_value``.
    """
    schema = _manifest_config_schema(plugin_dir)
    if not schema:
        return []
    from hermes_cli.config import get_env_value, load_config_readonly
    entry = _plugin_settings_entry(load_config_readonly() or {}, plugin_id) or {}
    raw_current = entry.get("settings")
    current: Mapping[str, Any] = raw_current if isinstance(raw_current, Mapping) else {}
    fields: list[dict[str, Any]] = []
    for key, spec in schema.items():
        try:
            _plugin_relative_segments(key)
        except ValueError:
            continue  # a key the plugin could never read through ctx.get_config
        kind = _field_type(spec)
        if kind == "object_list":
            fields.append(_object_list_field(plugin_id, key, spec, current.get(key), get_env_value))
            continue
        field = _scalar_field_meta(key, spec)
        if kind == "secret":
            env = secret_env_name(plugin_id, key, spec)
            field.update({"env": env, "has_value": bool(get_env_value(env))})
        else:
            field["value"] = current.get(key, spec.get("default"))
        fields.append(field)
    return fields


def _validate_scalar_value(label: str, spec: Mapping[str, Any], value: Any) -> None:
    kind = _field_type(spec)
    if kind == "secret":
        raise ValueError(f"{label} is a secret; it is stored in .env, not config.yaml")
    expected = _VALUE_TYPES[kind]
    if not isinstance(value, expected) or (isinstance(value, bool) and bool not in expected):
        raise ValueError(f"{label} should be {kind} (got {type(value).__name__})")
    if kind == "enum" and value not in [str(c) for c in spec.get("choices", spec.get("enum"))]:
        raise ValueError(f"{label} must be one of the declared choices")


def _normalize_object_list(
    plugin_id: str, plugin_dir: Optional[Path], key: str, spec: Mapping[str, Any], value: Any,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Validate and normalize an ``object_list`` value; returns ``(items, active_env_names)``."""
    from hermes_cli.config_env_routing import is_env_owned_elsewhere
    from hermes_cli.plugins_context import _BLOCKED_SECRET_ENV_VARS

    if problems := object_list_spec_problems(key, spec):
        raise ValueError(f"{key!r} has an invalid object_list schema: {'; '.join(problems)}")
    if not isinstance(value, list):
        raise ValueError(f"{key!r} should be object_list (got {type(value).__name__})")
    max_items = spec.get("max_items")
    if isinstance(max_items, int) and not isinstance(max_items, bool) and len(value) > max_items:
        raise ValueError(f"{key!r} accepts at most {max_items} item(s) (got {len(value)})")
    fields_map = {str(k): v for k, v in spec["fields"].items()}
    secret_keys = {k for k, v in fields_map.items() if _field_type(v) == "secret"}
    seen_ids: set[str] = set()
    active_envs: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(value):
        if not isinstance(raw_item, Mapping):
            raise ValueError(f"{key}[{idx}] should be a mapping (got {type(raw_item).__name__})")
        raw_id = raw_item.get(OBJECT_LIST_RESERVED_FIELD)
        if raw_id is None or raw_id == "":
            item_id = secrets.token_hex(4)
            while item_id in seen_ids:
                item_id = secrets.token_hex(4)
        else:
            item_id = str(raw_id).strip()
            if not _ITEM_ID_RE.fullmatch(item_id):
                raise ValueError(f"{key}[{idx}].id {item_id!r} is invalid")
        if item_id in seen_ids:
            raise ValueError(f"{key}[{idx}].id {item_id!r} is duplicated")
        seen_ids.add(item_id)

        derived_envs: dict[str, str] = {}
        for skey in secret_keys:
            env = item_secret_env_name(plugin_id, key, item_id, skey)
            if env.upper() in _BLOCKED_SECRET_ENV_VARS or is_env_owned_elsewhere(env.upper(), plugin_dir):
                raise ValueError(f"{key}[{idx}].{skey}: derived env var {env!r} is reserved")
            if env in active_envs:
                raise ValueError(f"{key}[{idx}].{skey}: derived env var {env!r} collides with another item")
            derived_envs[skey] = env
            active_envs.add(env)

        normalized: dict[str, Any] = {OBJECT_LIST_RESERVED_FIELD: item_id}
        for raw_fkey, fval in raw_item.items():
            fkey = str(raw_fkey)
            if fkey == OBJECT_LIST_RESERVED_FIELD:
                continue
            if fkey in secret_keys:
                raise ValueError(f"{key}[{idx}].{fkey} is a secret; it is stored in .env, not config.yaml")
            if fkey.endswith("_env") and (base := fkey[:-4]) in secret_keys:
                if fval != derived_envs[base]:
                    raise ValueError(f"{key}[{idx}].{fkey} must equal {derived_envs[base]!r}")
                continue
            fspec = fields_map.get(fkey)
            if fspec is None:
                raise ValueError(f"{key}[{idx}].{fkey!r} is not declared in {key}.fields")
            _validate_scalar_value(f"{key}[{idx}].{fkey!r}", fspec, fval)
            normalized[fkey] = fval
        for skey, env in derived_envs.items():
            normalized[f"{skey}_env"] = env
        out.append(normalized)
    return out, active_envs


def _removed_item_secret_envs(
    plugin_id: str, key: str, spec: Mapping[str, Any], previous_items: Any, active_envs: set[str],
) -> list[str]:
    if not isinstance(previous_items, list):
        return []
    fields = spec.get("fields")
    if not isinstance(fields, Mapping):
        return []
    secret_keys = [str(k) for k, v in fields.items() if isinstance(v, Mapping) and _field_type(v) == "secret"]
    removed: list[str] = []
    for raw_item in previous_items:
        if not isinstance(raw_item, Mapping):
            continue
        item_id = str(raw_item.get(OBJECT_LIST_RESERVED_FIELD) or "").strip()
        if not _ITEM_ID_RE.fullmatch(item_id):
            continue
        for skey in secret_keys:
            env = item_secret_env_name(plugin_id, key, item_id, skey)
            if env not in active_envs:
                removed.append(env)
    return removed


def save_plugin_settings(plugin_id: str, plugin_dir: Optional[Path], values: Mapping[str, Any]) -> list[str]:
    """Write ``values`` (``{key: value}``) for the plugin's schema keys; returns the keys written.

    Raises ``ValueError`` on an unknown key, a type mismatch, an enum value outside ``choices`` or a
    secret (secrets go to ``.env`` through the credential route, never ``config.yaml``);
    ``PermissionError`` propagates from the shared writer (managed installs / managed keys).
    """
    schema = _manifest_config_schema(plugin_dir)
    plan: list[tuple] = []
    removed_envs: list[str] = []
    current_settings: Mapping[str, Any] = {}
    if any(_field_type(schema[str(k)]) == "object_list" for k in values if str(k) in schema):
        from hermes_cli.config import load_config_readonly
        entry = _plugin_settings_entry(load_config_readonly() or {}, plugin_id) or {}
        raw_current = entry.get("settings")
        if isinstance(raw_current, Mapping):
            current_settings = raw_current
    for key, value in values.items():
        spec = schema.get(str(key))
        if spec is None:
            raise ValueError(f"{key!r} is not declared in the plugin's config_schema")
        kind = _field_type(spec)
        if kind == "object_list":
            normalized, active_envs = _normalize_object_list(plugin_id, plugin_dir, str(key), spec, value)
            removed_envs.extend(_removed_item_secret_envs(
                plugin_id, str(key), spec, current_settings.get(str(key)), active_envs,
            ))
            plan.append((str(key), _plugin_relative_segments(str(key)), normalized))
            continue
        _validate_scalar_value(repr(key), spec, value)
        plan.append((str(key), _plugin_relative_segments(str(key)), value))
    for key, segments, value in plan:
        save_plugin_setting(plugin_id, segments, value)
    if removed_envs:
        from hermes_cli.config import remove_env_value
        for env in removed_envs:
            remove_env_value(env, only_if_stored=True)
    return [key for key, _segments, _value in plan]
