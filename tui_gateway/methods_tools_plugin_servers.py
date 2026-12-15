"""Per-server rows of an installed portable plugin for ``plugins.manage list`` (``methods_tools._plugin_rows``).

Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare.
"""

from __future__ import annotations

from pathlib import Path

from .method_ctx import bind_module


def _plugin_server_rows(
    plugin_dir: Path | None, key: str, *, portable: bool, native: dict,
    registered: tuple[dict, dict], catalog_titles: dict[str, str] | None = None,
) -> list[dict]:
    if not portable or plugin_dir is None:
        return []
    from hermes_cli.agent_plugins import load_agent_plugin
    from hermes_cli.plugins_manifest import _portable_data_namespace
    from hermes_constants import get_hermes_home

    data_dir = get_hermes_home() / "plugin-data" / _portable_data_namespace(key)
    package = load_agent_plugin(plugin_dir, data_dir)
    # mcp.json defines the servers. Optional extension metadata only describes them.
    declared = package.mcp_servers
    server_name_for = _tools_mod("hermes_cli.plugins_manifest").portable_mcp_server_name
    liveness = _tools_mod("tools.mcp.errors")
    store = _tools_mod("tools.mcp.models").get_runtime_store()
    resolve_key = _tools_mod("tools.mcp.models")._resolve_server_key
    # The server sentence's app name: the curated catalog title when the package is a catalog
    # install, else the manifest name, else the server slug the declaration carries — a raw
    # slug reads like an error code (#119975). *catalog_titles* is pre-resolved by the caller
    # (one live-catalog resolution per listing): a per-plugin ``get_live_catalog_entry`` would
    # re-resolve the whole catalog once per installed plugin.
    display_name = str(package.manifest.get("name") or "") or None
    sidecar = _tools_mod("hermes_cli.plugins_cmd_catalog").catalog_install_record(plugin_dir)
    if sidecar:
        title = (catalog_titles or {}).get(str(sidecar.get("catalog_name") or ""))
        if title:
            display_name = title
    rows = []
    owners, configs = registered
    for name in sorted(declared):
        internal_name = server_name_for(key, name)
        # A duplicate declaration skipped by the loader cannot disable the winner's server.
        if owners.get(internal_name, key) != key:
            continue
        if not _package_server_matches(native, internal_name, configs.get(internal_name, declared[name])):
            continue
        connection_key = resolve_key(internal_name)
        server = store.servers.get(connection_key)
        connected = server is not None and (server.session is not None or server._is_recycled_stdio())
        if connected:
            rows.append({"name": name, "state": "connected", "sentence": ""})
            continue
        decl = _tools_mod("hermes_platform.declaration").lookup(internal_name)
        status = liveness.status(internal_name)
        if decl is None or status is None:
            rows.append({"name": name, "state": "unknown", "sentence": ""})
            continue
        rows.append({
            "name": name,
            "state": status.state,
            "sentence": liveness.describe(decl, status.availability, status.state, display_name),
        })
    return rows


def _package_server_matches(native: dict, name: str, config: dict | None) -> bool:
    if name not in native:
        return True
    identity = _tools_mod("tools.mcp.transport").server_identity  # ty: ignore[unresolved-reference]  # bound by method_ctx
    return identity(native[name]) == identity(config)


def _portable_server_tools(manager, native: dict) -> dict[str, set[str]]:
    """Tools each portable package's own MCP servers registered: live connections plus lazily
    cached (not yet connected) ones. A name the user's native config claims for a different server
    credits no package: the native entry is the one that runs (``_portable_mcp_servers``)."""
    store = _tools_mod("tools.mcp.models").get_runtime_store()
    resolve_key = _tools_mod("tools.mcp.models")._resolve_server_key
    declared = manager.get_portable_mcp_servers()
    listed: dict[str, set[str]] = {}
    for server_name, owner in manager.get_portable_mcp_server_plugins().items():
        names = listed.setdefault(owner, set())
        if not _package_server_matches(native, server_name, declared.get(server_name)):
            continue
        key = resolve_key(server_name)
        names.update(getattr(store.servers.get(key), "_registered_tool_names", None) or ())
        names.update(store.lazy_tool_names.get(key) or ())
    return listed


def _plugin_tool_ownership() -> tuple[dict[str, list[str]], dict]:
    """The exact tool names each loaded plugin's OWN code registered, by manifest key.

    Desktop lets a plugin's desktop half render media only from these, so the answer comes
    from the loader's and the MCP client's records, never from a manifest claim or a name prefix.
    Native: names the plugin registered, minus built-in tool names (an approved override of
    ``text_to_speech`` is still the core voice reply to the user). Portable: the tools each MCP
    server the loader attributed to the package registered (``_portable_server_tools``; a server
    that never connected or cached its tools owns nothing yet). A name two packages list belongs
    to neither."""
    plugins_mod = _tools_mod("hermes_cli.plugins")
    toolsets = _tools_mod("tools.toolsets")
    plugins_mod.discover_plugins()
    manager = plugins_mod.get_plugin_manager()
    native = _tools_mod("hermes_cli.config").load_config().get("mcp_servers")
    native = native if isinstance(native, dict) else {}
    builtin = set(toolsets._HERMES_CORE_TOOLS)
    for entry in toolsets.TOOLSETS.values():
        builtin.update(entry.get("tools", ()))
    listed = {key: set(loaded.tools_registered) - builtin for key, loaded in manager._plugins.items()}
    for owner, names in _portable_server_tools(manager, native).items():
        listed.setdefault(owner, set()).update(names)
    seen: dict[str, int] = {}
    for names in listed.values():
        for name in names:
            seen[name] = seen.get(name, 0) + 1
    return {key: sorted(n for n in names if seen[n] == 1) for key, names in listed.items()}, native


def register(server) -> None:
    bind_module(globals(), server)
