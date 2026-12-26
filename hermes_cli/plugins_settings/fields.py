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
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from hermes_cli.plugins_settings import choices as dyn
from hermes_cli.plugins_state import _plugin_relative_segments, _plugin_settings_entry, save_plugin_setting

logger = logging.getLogger(__name__)

# manifest ``type`` → wire field type the renderer keys its component table on.
_FIELD_TYPES: dict[str, str] = {
    "str": "string", "string": "string",
    "int": "number", "integer": "number", "float": "number", "number": "number",
    "bool": "boolean", "boolean": "boolean",
    "list": "json", "array": "json", "dict": "json", "object": "json",
    "secret": "secret",
}
# wire field type → Python types a saved value must have (bool is excluded from number on purpose).
_VALUE_TYPES: dict[str, tuple] = {
    "string": (str,), "enum": (str,), "number": (int, float), "boolean": (bool,), "json": (list, dict),
}
_ENV_NAME_CLEAN_RE = re.compile(r"[^A-Z0-9]+")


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


def _field_type(spec: Mapping[str, Any]) -> str:
    """The wire type *spec* declares; a ``string`` field that offers choices renders as ``enum``."""
    if spec.get("secret") is True:
        return "secret"
    return _FIELD_TYPES.get(str(spec.get("type") or "str").lower(), "string")


def _choices_ref(spec: Mapping[str, Any]) -> Optional[str]:
    return dyn.choices_from_ref(spec) if _field_type(spec) == "string" else None


def _field_choices(spec: Mapping[str, Any], dynamic: Optional[list[tuple]]) -> Optional[list[tuple]]:
    """``[(value, label), ...]`` the field offers, ``None`` for free text. One rule for rendering and save
    validation: the resolved ``choices_from`` result when there is one, else the static choices."""
    return (dynamic or dyn.static_choices(spec)) if _field_type(spec) == "string" else None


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


def _current_settings(plugin_id: str) -> Mapping[str, Any]:
    from hermes_cli.config import load_config_readonly
    entry = _plugin_settings_entry(load_config_readonly() or {}, plugin_id) or {}
    raw = entry.get("settings")
    return raw if isinstance(raw, Mapping) else {}


def _renderable_schema(plugin_dir: Optional[Path]) -> dict[str, Mapping[str, Any]]:
    schema: dict[str, Mapping[str, Any]] = {}
    for key, spec in _manifest_config_schema(plugin_dir).items():
        try:
            _plugin_relative_segments(key)
        except ValueError:
            continue  # a key the plugin could never read through ctx.get_config
        schema[key] = spec
    return schema


def _build_field(plugin_id: str, key: str, spec: Mapping[str, Any], current: Mapping[str, Any],
                 dynamic: Optional[list[tuple]]) -> dict[str, Any]:
    from hermes_cli.config import get_env_value
    choices = _field_choices(spec, dynamic)
    kind = "enum" if choices else _field_type(spec)
    field: dict[str, Any] = {
        "key": key, "type": kind,
        "label": str(spec.get("label") or spec.get("title") or key),
        "description": str(spec.get("description") or ""),
        "required": bool(spec.get("required")),
    }
    if kind == "secret":
        env = secret_env_name(plugin_id, key, spec)
        return {**field, "env": env, "has_value": bool(get_env_value(env))}
    value = current.get(key, spec.get("default"))
    if choices:
        # ``choices`` stays the list of values older clients render; labels ride alongside.
        choices = dyn.offered(choices, value)
        field["choices"] = [v for v, _label in choices]
        if any(v != label for v, label in choices):
            field["choice_labels"] = [label for _v, label in choices]
    if "default" in spec:
        field["default"] = spec["default"]
    return {**field, "value": value}


def plugin_settings_fields_many(plugins: Sequence[tuple[str, Optional[Path]]], *,
                                run_plugin_code: bool = True) -> list[list[dict[str, Any]]]:
    """:func:`plugin_settings_fields` for each ``(plugin_id, plugin_dir)``, in order.

    Every uncached ``choices_from`` in the batch starts at once and they share one
    ``choices.LIST_BUDGET_SECS`` deadline, so N slow fields cost about one budget, not N deadlines.
    ``run_plugin_code=False`` calls none of them and renders their fallback."""
    staged = []
    for plugin_id, plugin_dir in plugins:
        schema = _renderable_schema(plugin_dir)
        current = _current_settings(plugin_id) if schema else {}
        pending = {key: dyn.begin_choices_from(plugin_id, key, ref, current, use_cache=True)
                   for key, spec in schema.items() if run_plugin_code and (ref := _choices_ref(spec))}
        staged.append((plugin_id, schema, current, pending))
    # The budget covers plugin code only: it starts once every worker is running, after discovery.
    deadline = time.monotonic() + dyn.LIST_BUDGET_SECS
    out = []
    for plugin_id, schema, current, pending in staged:
        resolved = {key: wait(deadline) for key, wait in pending.items()}
        out.append([_build_field(plugin_id, key, spec, current, resolved.get(key)) for key, spec in schema.items()])
    return out


def plugin_settings_fields(plugin_id: str, plugin_dir: Optional[Path], *,
                           run_plugin_code: bool = True) -> list[dict[str, Any]]:
    """Renderable settings fields for one plugin: schema + the current value of each key.

    Secret fields never carry the value — only ``env`` (where it lives) and ``has_value``.
    """
    return plugin_settings_fields_many([(plugin_id, plugin_dir)], run_plugin_code=run_plugin_code)[0]


def _check_value(plugin_id: str, key: str, spec: Mapping[str, Any], value: Any, current: Mapping[str, Any]) -> None:
    """``ValueError`` unless the field accepts *value*."""
    ref = _choices_ref(spec)
    dynamic = (dyn.begin_choices_from(plugin_id, key, ref, current, use_cache=False)(
        time.monotonic() + dyn.SAVE_TIMEOUT_SECS) if ref else None)
    choices = _field_choices(spec, dynamic)
    kind = "enum" if choices else _field_type(spec)
    if kind == "secret":
        raise ValueError(f"{key!r} is a secret; it is stored in .env, not config.yaml")
    expected = _VALUE_TYPES[kind]
    if not isinstance(value, expected) or (isinstance(value, bool) and bool not in expected):
        raise ValueError(f"{key!r} should be {kind} (got {type(value).__name__})")
    unchanged = key in current and current[key] == value
    if choices and not unchanged and value not in [v for v, _label in choices]:
        raise ValueError(f"{key!r} must be one of the declared choices")


def save_plugin_settings(plugin_id: str, plugin_dir: Optional[Path], values: Mapping[str, Any]) -> list[str]:
    """Write ``values`` (``{key: value}``) for the plugin's schema keys; returns the keys written.

    Raises ``ValueError`` on an unknown key, a type mismatch, an enum value outside the field's choices
    (``choices_from`` is resolved fresh, not from the cache; the unchanged stored value stays accepted even
    when no longer offered) or a secret (secrets go to ``.env`` through the credential route, never
    ``config.yaml``); ``PermissionError`` propagates from the shared writer (managed installs / managed keys).
    """
    schema = _manifest_config_schema(plugin_dir)
    current = _current_settings(plugin_id)
    plan: list[tuple] = []
    for key, value in values.items():
        spec = schema.get(str(key))
        if spec is None:
            raise ValueError(f"{key!r} is not declared in the plugin's config_schema")
        _check_value(plugin_id, str(key), spec, value, current)
        plan.append((str(key), _plugin_relative_segments(str(key)), value))
    try:
        for key, segments, value in plan:
            save_plugin_setting(plugin_id, segments, value)
    finally:
        if any(_choices_ref(spec) for spec in schema.values()):  # even a partial write changed what they see
            dyn.invalidate_choices(plugin_id)
    return [key for key, _segments, _value in plan]
