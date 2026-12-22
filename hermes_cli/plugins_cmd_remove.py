"""``hermes plugins remove``: tree + install-metadata removal kept consistent, config bookkeeping, and the
dashboard/TUI remove path.

Sibling of :mod:`hermes_cli.plugins_cmd` (the facade re-exports the names other modules use and is
imported late here, never at module level).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from hermes_cli.plugins_cmd_listing import _literal

logger = logging.getLogger(__name__)


def _pc():
    """The facade, read at call time: tests patch ``plugins_cmd.<name>`` and sibling calls must see it."""
    from hermes_cli import plugins_cmd
    return plugins_cmd


_PENDING_DELETE_DIR = "plugin-pending-delete"


def _pending_delete_root() -> Path:
    """``<HERMES_HOME>/cache/plugin-pending-delete``: trees a running process still held at removal."""
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / _PENDING_DELETE_DIR


def sweep_pending_plugin_deletes() -> None:
    """Delete what an earlier remove parked because another process held it; cheap when empty.
    A ``<name>.path`` note names a stripped tree that could not even be moved out of ``plugins/``."""
    root = _pending_delete_root()
    if not root.is_dir():
        return
    for entry in root.iterdir():
        if entry.suffix == ".path" and entry.is_file():
            held = Path(entry.read_text(encoding="utf-8-sig").strip())
            _pc().rmtree_readonly(held, ignore_errors=True)
            if not held.exists():
                entry.unlink(missing_ok=True)
        else:
            _pc().rmtree_readonly(entry, ignore_errors=True)


def _discard_tree(tree: Path) -> None:
    """Delete *tree*. On Windows a running gateway / plugin host that loaded the plugin keeps its
    native modules mapped and its open files locked (WinError 5/32), and deleting stops at the first
    one. The rest is then moved out of ``plugins/`` into the pending-delete area, so nothing loadable
    stays behind, and the sweep at the next start finishes the job."""
    try:
        _pc().rmtree_readonly(tree)
        return
    except PermissionError:
        if os.name != "nt" or not tree.exists():
            raise
    root = _pending_delete_root()
    root.mkdir(parents=True, exist_ok=True)
    parked = Path(tempfile.mkdtemp(prefix=f"{tree.name}-", dir=root)) / "plugin"
    try:
        os.replace(tree, parked)  # same volume (both under HERMES_HOME): a rename, allowed on mapped DLLs
    except OSError:
        # A held directory itself (a process's cwd, an open handle on it) cannot even be renamed. Strip
        # its manifests so the remnant no longer loads, and leave the files to the next start.
        for name in ("plugin.yaml", "plugin.yml", "plugin.json", "__init__.py"):
            (tree / name).unlink(missing_ok=True)
        (root / f"{tree.parent.name}-{tree.name}.path").write_text(str(tree), encoding="utf-8")


def _remove_plugin_core(target: Path) -> None:
    """Remove one plugin and its metadata without splitting their state."""
    if target.name not in _pc()._read_install_metadata():
        _discard_tree(target)
        return
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.remove-", dir=target.parent))
    backup = staging / "plugin"
    try:
        os.replace(target, backup)
    except PermissionError:
        _pc().rmtree_readonly(staging, ignore_errors=True)
        if os.name != "nt":
            raise
        # Windows refuses to rename a directory another process holds open; record removal first
        # (the plugin is uninstalled from this point), then discard the tree in place.
        _pc()._update_install_record(target.name, lambda _current: None)
        _discard_tree(target)
        return
    try:
        _pc()._update_install_record(target.name, lambda _current: None)
    except Exception:
        try:
            os.replace(backup, target)
        except OSError as restore_exc:
            raise _pc().PluginOperationError(
                f"Plugin metadata update failed and '{target.name}' could not be "
                f"restored automatically; recovery copy remains at {backup}."
            ) from restore_exc
        _pc().rmtree_readonly(staging, ignore_errors=True)
        raise
    _discard_tree(staging)


def cmd_remove(name: str, *, force: bool = False) -> None:
    """Remove an installed plugin by name; *force* even while it runs a profile elsewhere."""
    console = _pc()._console()
    plugins_dir = _pc()._plugins_dir()
    target = _pc()._require_installed_plugin(name, plugins_dir, console)
    try:
        result = _remove_user_plugin(plugins_dir, name, target, force=force)
    except _pc().PluginRunsProfile as exc:
        _pc()._fail(console, _literal("Error:", "red").append(f" {exc}"))
    except (OSError, _pc().PluginOperationError) as exc:
        _pc()._fail(console, _literal("Error:", "red").append(f" Could not remove plugin '{name}': {exc}"))
    console.print()
    console.print("[red]✗[/red] Plugin", _literal(name, "bold"), "removed from", _literal(plugins_dir))
    if result.get("cleared_memory_provider"):
        console.print("[yellow]memory.provider pointed at this plugin and was reset; "
                      "run `hermes memory setup` to pick another.[/yellow]")
    console.print()


def _refuse_remove_while_running(name: str, path: Path, entries: list) -> None:
    """``PluginRunsProfile`` when a marker names *path* (a plugin, a category folder or a link to either) or
    any plugin in it. Paths are compared resolved: a linked home or plugin has two spellings."""
    root = path.resolve()
    _pc()._refuse_while_running_profiles(name, _pc()._marker_folder_names(path), action="remove")
    for entry in entries:
        if entry[3] == "entrypoint":  # no folder
            continue
        folder = Path(str(entry[4])).resolve()
        if folder.is_relative_to(root):
            _pc()._refuse_while_running_profiles(
                name if folder == root else entry[5], _pc()._marker_names(entry[5], entries), action="remove")


def _remove_user_plugin(plugins_dir: Path, name: str, target: Path, *, force: bool = False) -> dict[str, Any]:
    """Shared ``remove`` tail for the CLI, the dashboard and the ``plugins.manage`` RPC.

    *target* is the resolved directory; when ``plugins_dir/name`` itself is a symlink only the link
    goes — the tree it points at may be another installed plugin (a dev alias to a sibling checkout),
    and following it deleted that plugin plus its install metadata while the alias stayed dangling.
    Config bookkeeping (aliases, toolset) is gathered before the tree disappears. Raises
    ``PluginRunsProfile`` with nothing changed while the plugin runs a profile elsewhere, unless *force*.
    """
    link = plugins_dir / name.strip("/")
    entries = _pc()._discover_all_plugins(for_maintenance=True)
    if not force:
        _refuse_remove_while_running(name, link if link.is_symlink() else target, entries)
    if link.is_symlink():
        link.unlink()
        return {"ok": True, "name": name, **_pc()._forget_plugin_config({link.name})}
    entry = next((e for e in entries if e[3] != "entrypoint" and Path(str(e[4])).resolve() == target.resolve()), None)
    key = entry[5] if entry else target.name
    aliases = _pc()._plugin_aliases(key, entries) | {target.name}
    from hermes_cli.agent_plugins import load_agent_plugin
    from hermes_cli.plugin_oauth import forget_plugin_grants, plugin_key
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_cli.plugins_manifest import portable_mcp_server_name
    grant_key = plugin_key(target)  # grants are stored by directory key, which the manifest name may not match
    owned_mcp_servers: set[str] = set()
    try:
        discover_plugins()
        owners_fn = getattr(get_plugin_manager(), "get_portable_mcp_server_plugins", None)
        active_owners: dict[str, str] = owners_fn() if callable(owners_fn) else {}
        owned_mcp_servers = {srv for srv, owner in active_owners.items() if owner in aliases}
        # A disabled plugin is skipped by discover_plugins(); clear its declared servers only when no other active plugin owns them.
        pkg = load_agent_plugin(target, target)
        for srv in pkg.mcp_servers:
            srv_name = portable_mcp_server_name(key, srv)
            if srv_name not in active_owners:
                owned_mcp_servers.add(srv_name)
    except (OSError, ValueError):
        logger.debug("Failed to inspect portable MCP server owners for removed plugin %s", key, exc_info=True)
    _pc()._toggle_plugin_toolset(key, enable=False)
    _remove_plugin_core(target)
    forget_plugin_grants(grant_key)  # a later plugin installed under the same key must not inherit the sign-in
    return {"ok": True, "name": name, **_pc()._forget_plugin_config(aliases, mcp_servers=owned_mcp_servers)}


def dashboard_remove_user_plugin(name: str, *, force: bool = False) -> dict[str, Any]:
    """Delete a plugin tree under ``~/.hermes/plugins/`` only; *force* even while it runs a profile elsewhere."""
    plugins_dir = _pc()._plugins_dir()
    entries = _pc()._discover_all_plugins()
    target = _pc()._user_installed_plugin_dir(name)
    # A broken install can leave its bundled namesake in the display inventory.
    leaf = plugins_dir / name
    # For a validated alias the removal tail unlinks the leaf, not its target.
    exact_broken = leaf in entries.errors and target is not None and (
        leaf.is_symlink() or target == plugins_dir.resolve() / name
    )
    if not exact_broken and any(n == name and src == "bundled" for n, _ver, _d, src, _path, _key in entries):
        return {"ok": False, "error": "Bundled plugins cannot be removed from the dashboard."}
    if target is None:
        return {"ok": False, "error": f"Plugin '{name}' was not found under {plugins_dir}."}
    try:
        return _remove_user_plugin(plugins_dir, name, target, force=force)
    except _pc().PluginRunsProfile as exc:
        return {"ok": False, "error": str(exc)}
    except (OSError, _pc().PluginOperationError) as exc:
        return {"ok": False, "error": f"Could not remove plugin '{name}': {exc}"}
