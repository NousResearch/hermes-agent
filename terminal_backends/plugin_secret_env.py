"""Env names plugins keep their own secrets under: a ``config_schema`` ``type: secret`` field's
``.env`` name (:func:`hermes_cli.plugins_settings.secret_env_name`), each saved ``object_list``
entry's derived secret env name (:func:`hermes_cli.plugins_settings.item_secret_env_name`), and a
non-platform manifest's ``requires_env`` entry marked ``secret``/``password``. Platform manifests
are covered by the adapter policy (``local_env_policy._home_adapter_secret_env``). The terminal
scrub drops these names unless ``terminal.env_passthrough`` or a skill's
``required_environment_variables`` passes them through, so they stay registrable, unlike the
provider tier."""

import os
from collections.abc import Mapping
from pathlib import Path

from agent.safe_worker_policy import safe_worker_enabled
from hermes_cli.config import _platform_manifest_env_entries, load_config_readonly
from hermes_cli.plugin_identity import is_skipped_plugin_dir
from hermes_cli.plugins_discovery import scan_directory
from hermes_cli.plugins_manifest import OBJECT_LIST_RESERVED_FIELD
from hermes_cli.plugins_settings.fields import (
    _ITEM_ID_RE,
    _field_type,
    _manifest_config_schema,
    item_secret_env_name,
    secret_env_name,
)
from hermes_cli.plugins_state import _plugin_settings_entry
from hermes_constants import get_hermes_home, hermes_home_key
from utils.files import file_signature

_MANIFEST_FILES = ("plugin.yaml", "plugin.yml", "plugin.json")
_HOME_CACHE: dict[str, tuple] = {}


def _schema_object_list_refs(plugin_id: str, group_key: str, spec: Mapping) -> list[tuple[str, str, str]]:
    fields = spec.get("fields")
    if not isinstance(fields, Mapping):
        return []
    return [
        (plugin_id, group_key, str(fkey))
        for fkey, fspec in fields.items()
        if isinstance(fspec, Mapping) and _field_type(fspec) == "secret"
    ]


def _manifest_secret_names(manifests, editor_schemas) -> tuple[frozenset[str], tuple[tuple[str, str, str], ...]]:
    names: set[str] = set()
    object_list_refs: set[tuple[str, str, str]] = set()
    for manifest in manifests:
        plugin_id = manifest.key or manifest.name
        for schema in (manifest.config_schema, editor_schemas.get(manifest.path, {})):
            for key, spec in schema.items():
                kind = _field_type(spec)
                if kind == "secret":
                    names.add(secret_env_name(plugin_id, key, spec))
                elif kind == "object_list":
                    object_list_refs.update(_schema_object_list_refs(plugin_id, str(key), spec))
        if manifest.kind != "platform":
            names.update(name for name, _shaped, meta in _platform_manifest_env_entries(
                {"requires_env": manifest.requires_env}, optional=False) if meta.get("password") or meta.get("secret"))
    return frozenset(name.upper() for name in names), tuple(sorted(object_list_refs))


def _object_list_secret_names(refs: tuple[tuple[str, str, str], ...]) -> frozenset[str]:
    if not refs:
        return frozenset()
    config = load_config_readonly() or {}
    names: set[str] = set()
    for plugin_id, group_key, subkey in refs:
        entry = _plugin_settings_entry(config, plugin_id)
        settings = entry.get("settings") if isinstance(entry, Mapping) else None
        raw_items = settings.get(group_key) if isinstance(settings, Mapping) else None
        if not isinstance(raw_items, list):
            continue
        for raw_item in raw_items:
            if not isinstance(raw_item, Mapping):
                continue
            item_id = str(raw_item.get(OBJECT_LIST_RESERVED_FIELD) or "").strip()
            if _ITEM_ID_RE.fullmatch(item_id):
                names.add(item_secret_env_name(plugin_id, group_key, item_id, subkey).upper())
    return frozenset(names)


def _manifest_stamp(root: str, depth: int = 0) -> tuple:
    """Signature of every manifest in ``scan_directory``'s layout under *root* (``<name>/`` and,
    below a manifest-less dir, ``<category>/<name>/``): an install, removal or edit changes it."""
    try:
        with os.scandir(root) as it:
            children = sorted(
                entry.path for entry in it if not is_skipped_plugin_dir(entry.name) and entry.is_dir()
            )
    except OSError:
        return ()
    stamp: list = []
    for child in children:
        sigs = []
        for file_name in _MANIFEST_FILES:
            try:
                sigs.append((file_name, file_signature(os.stat(os.path.join(child, file_name)))))
            except OSError:
                continue
        if sigs:
            stamp.append((child, tuple(sigs)))
        elif depth == 0:
            stamp.extend(_manifest_stamp(child, 1))
    return tuple(stamp)


def plugin_secret_env() -> frozenset:
    """Upper-folded secret names of the plugins installed in the bound profile's ``<home>/plugins``
    (bundled plugins are not scanned), cached per home on the manifest stamp. ``object_list``
    per-item secret names are resolved against the profile's current config on each call so added
    entries are scrubbed immediately even without editing the manifest."""
    if safe_worker_enabled():
        return frozenset()
    home = get_hermes_home()
    root = str(home / "plugins")
    key, stamp = hermes_home_key(home), _manifest_stamp(root)
    cached = _HOME_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        static_names, object_list_refs = cached[1], cached[2]
    else:
        manifests = scan_directory(Path(root), "user")
        # Only this pairing makes discovery use YAML and the settings editor use JSON.
        editor_schemas = {
            path: _manifest_config_schema(Path(path)) for path, sigs in stamp
            if {name for name, _ in sigs} == {"plugin.yml", "plugin.json"}
        }
        static_names, object_list_refs = _manifest_secret_names(manifests, editor_schemas)
        # A transient read error can drop a manifest without changing its stat signature.
        if all(editor_schemas.values()) and {m.path for m in manifests} == {directory for directory, _ in stamp}:
            _HOME_CACHE[key] = (stamp, static_names, object_list_refs)
    dynamic_names = _object_list_secret_names(object_list_refs)
    return static_names | dynamic_names if dynamic_names else static_names
