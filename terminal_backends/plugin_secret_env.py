"""Env names plugins keep their own secrets under: a ``config_schema`` ``type: secret`` field's
``.env`` name (:func:`hermes_cli.plugins_settings.secret_env_name`) and a non-platform manifest's
``requires_env`` entry marked ``secret``/``password``. Platform manifests are covered by the adapter
policy (``local_env_policy._home_adapter_secret_env``). The terminal scrub drops these names unless
``terminal.env_passthrough`` or a skill's ``required_environment_variables`` passes them through, so
they stay registrable, unlike the provider tier."""

import os
from pathlib import Path

from agent.safe_worker_policy import safe_worker_enabled
from hermes_cli.config import _platform_manifest_env_entries
from hermes_cli.plugin_identity import is_skipped_plugin_dir
from hermes_cli.plugins_discovery import scan_directory
from hermes_cli.plugins_settings.fields import _field_type, _manifest_config_schema, secret_env_name
from hermes_constants import get_hermes_home, hermes_home_key
from utils.files import file_signature

_MANIFEST_FILES = ("plugin.yaml", "plugin.yml", "plugin.json")
_HOME_CACHE: dict[str, tuple] = {}


def _manifest_secret_names(manifests, editor_schemas) -> frozenset:
    names: set[str] = set()
    for manifest in manifests:
        for schema in (manifest.config_schema, editor_schemas.get(manifest.path, {})):
            names.update(secret_env_name(manifest.key or manifest.name, key, spec)
                         for key, spec in schema.items() if _field_type(spec) == "secret")
        if manifest.kind != "platform":
            names.update(name for name, _shaped, meta in _platform_manifest_env_entries(
                {"requires_env": manifest.requires_env}, optional=False) if meta.get("password") or meta.get("secret"))
    return frozenset(name.upper() for name in names)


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
    (bundled plugins are not scanned), cached per home on the manifest stamp."""
    if safe_worker_enabled():
        return frozenset()
    home = get_hermes_home()
    root = str(home / "plugins")
    key, stamp = hermes_home_key(home), _manifest_stamp(root)
    cached = _HOME_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    manifests = scan_directory(Path(root), "user")
    # Only this pairing makes discovery use YAML and the settings editor use JSON.
    editor_schemas = {
        path: _manifest_config_schema(Path(path)) for path, sigs in stamp
        if {name for name, _ in sigs} == {"plugin.yml", "plugin.json"}
    }
    names = _manifest_secret_names(manifests, editor_schemas)
    # A transient read error can drop a manifest without changing its stat signature.
    if all(editor_schemas.values()) and {m.path for m in manifests} == {directory for directory, _ in stamp}:
        _HOME_CACHE[key] = (stamp, names)
    return names
