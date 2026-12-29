"""Env names plugins keep their own secrets under: a ``config_schema`` ``type: secret`` field's
``.env`` name (:func:`hermes_cli.plugins_settings.secret_env_name`), a non-platform manifest's
``requires_env`` entry marked ``secret``/``password``, and a ``${VAR}`` in the ``headers`` of a remote
server in a portable plugin's ``mcp.json``, which Hermes' own HTTP client sends. Platform manifests are
covered by the adapter policy (``local_env_policy._home_adapter_secret_env``). The terminal scrub drops
these names unless ``terminal.env_passthrough`` or a skill's ``required_environment_variables`` passes
them through, so they stay registrable, unlike the provider tier."""

import os
from pathlib import Path

from agent.safe_worker_policy import safe_worker_enabled
from hermes_cli.config import _ENV_REF_RE, _env_ref_var_name, _platform_manifest_env_entries
from hermes_cli.plugin_identity import is_skipped_plugin_dir
from hermes_cli.plugins_discovery import scan_directory
from hermes_cli.plugins_settings.fields import _field_type, _manifest_config_schema, secret_env_name
from hermes_cli.profile_env import is_global_env
from hermes_constants import get_hermes_home, hermes_home_key
from utils.files import file_signature

_MANIFEST_FILES = ("plugin.yaml", "plugin.yml", "plugin.json")
_MCP_FILE = "mcp.json"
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


def _mcp_header_names(manifests, home: Path) -> tuple[frozenset, bool]:
    """``(names, complete)``: the env names the portable plugins' remote MCP servers reference in
    ``headers``, read as the plugin loader reads ``mcp.json``; not complete when one could not be read.
    A process-wide name (``PATH``, ``USER``) in a header stays an ordinary variable."""
    names: set[str] = set()
    complete = True
    for manifest in manifests:
        if not manifest.portable:
            continue
        from hermes_cli.agent_plugins import _discover_mcp  # health: allow PLC0415 -- only a home with a portable plugin needs the package reader
        diagnostics: list = []
        try:
            servers = _discover_mcp(Path(manifest.path), home / "plugin-data", diagnostics, create_data=False)
        except (OSError, RuntimeError, ValueError):
            servers, complete = {}, False
        complete = complete and not any(d.scope == "mcp" for d in diagnostics)
        names.update(name for server in servers.values() for value in (server.get("headers") or {}).values()
                     for ref in _ENV_REF_RE.finditer(value) if (name := _env_ref_var_name(ref.group(1))))
    return frozenset(name.upper() for name in names if not is_global_env(name)), complete


def _manifest_stamp(root: str, depth: int = 0) -> tuple:
    """Signature of every manifest, with its ``mcp.json``, in ``scan_directory``'s layout under *root*
    (``<name>/`` and, below a manifest-less dir, ``<category>/<name>/``): an install, removal or edit
    changes it."""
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
        for file_name in (*_MANIFEST_FILES, _MCP_FILE):
            try:
                sigs.append((file_name, file_signature(os.stat(os.path.join(child, file_name)))))
            except OSError:
                continue
        if any(name != _MCP_FILE for name, _ in sigs):
            stamp.append((child, tuple(sigs)))
        elif depth == 0:
            stamp.extend(_manifest_stamp(child, 1))
    return tuple(stamp)


def plugin_secret_env() -> frozenset:
    """Upper-folded secret names of the plugins installed in the bound profile's ``<home>/plugins``
    (bundled plugins are not scanned)."""
    declared, headers = _home_names()
    return declared | headers


def plugin_mcp_header_env() -> frozenset:
    """The ``mcp.json`` header names alone: no stdio MCP server gets one implicitly, whereas a
    plugin's declared secret may be meant for the plugin's own server."""
    return _home_names()[1]


def _home_names() -> tuple[frozenset, frozenset]:
    """``(declared secrets, MCP header names)`` of the bound profile, cached per home on the manifest stamp."""
    if safe_worker_enabled():
        return frozenset(), frozenset()
    home = get_hermes_home()
    root = str(home / "plugins")
    key, stamp = hermes_home_key(home), _manifest_stamp(root)
    cached = _HOME_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1], cached[2]
    manifests = scan_directory(Path(root), "user")
    # Only this pairing makes discovery use YAML and the settings editor use JSON.
    editor_schemas = {
        path: _manifest_config_schema(Path(path)) for path, sigs in stamp
        if {name for name, _ in sigs} - {_MCP_FILE} == {"plugin.yml", "plugin.json"}
    }
    names = _manifest_secret_names(manifests, editor_schemas)
    headers, headers_complete = _mcp_header_names(manifests, home)
    if not headers_complete and cached is not None:
        headers |= cached[2]  # the running client still sends what the file named before it broke
    # A transient read error can drop a manifest without changing its stat signature.
    if (headers_complete and all(editor_schemas.values())
            and {m.path for m in manifests} == {directory for directory, _ in stamp}):
        _HOME_CACHE[key] = (stamp, names, headers)
    return names, headers
