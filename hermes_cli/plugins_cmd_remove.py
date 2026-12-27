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


def _marker_folder_names(path) -> set:
    """What a marker may call the plugin at *path* because of where it is installed: the folder's name, the
    link's when it is one, and the catalog entry it was installed as. Reads only."""
    from hermes_cli.plugins_cmd_catalog import installed_catalog_name
    folders = (Path(path), Path(path).resolve())
    return {name for folder in folders for name in (folder.name, installed_catalog_name(folder)) if name}


def _marker_names(key: str, entries: list, manifests: list | None = None) -> set:
    """Every name a marker may hold for the plugin *key*, by any copy the loader reads: *entries* lists one row
    per key and no project plugin, so a copy it leaves out (a bundled one behind a user copy, a project one) is
    read from its manifest, without loading it. Wider than ``_plugin_aliases``, whose names are deleted from
    config lists, where another plugin's entry could share a folder, catalog or hidden copy's name.
    Pass *manifests* to reuse one ``collect_directory_manifests`` scan across several keys."""
    from hermes_cli.plugins_discovery import collect_directory_manifests
    from hermes_cli.plugins_manifest import manifest_key
    names = _pc()._plugin_aliases(key, entries)
    for entry in entries:
        if entry[5] == key and entry[3] != "entrypoint":  # an entry point has no folder
            names |= _marker_folder_names(entry[4])
    for manifest in collect_directory_manifests() if manifests is None else manifests:
        if manifest_key(manifest) == key:
            names |= {manifest.name} if isinstance(manifest.name, str) and manifest.name.strip() else set()
            names |= _marker_folder_names(manifest.path) if manifest.path else set()
    return names


def _traversal_root(anchor: str, link_targets: dict[Path, Path | None]) -> Path:
    root = Path(anchor)
    if os.name != "posix" or anchor != "//":
        return root
    # Resolve only the POSIX root: full-path resolution would hide intermediate links.
    canonical = link_targets.get(root)
    if canonical is None:
        canonical = link_targets[root] = root.resolve()
    return canonical


def _path_traverses(found: Path, removed: Path, link_targets: dict[Path, Path | None]) -> bool:
    """Whether resolving *found* passes through the canonical directory entry *removed*."""
    parts = list(found.absolute().parts)
    current = _traversal_root(parts.pop(0), link_targets)
    links = 0
    while parts:
        part = parts.pop(0)
        if part == "..":
            current = current.parent
            continue
        candidate = current / part
        if candidate.is_relative_to(removed):
            return True
        if candidate not in link_targets:
            try:
                link_targets[candidate] = candidate.readlink() if candidate.is_symlink() else None
            except OSError:
                # The link may disappear or change after the manifest scan.
                return False
        target = link_targets[candidate]
        if target is None:
            current = candidate
            continue
        links += 1
        # A link cycle may appear after discovery collected a readable manifest.
        if links > 64:
            return False
        if target.is_absolute():
            current = _traversal_root(target.anchor, link_targets)
            parts = list(target.parts[1:]) + parts
        else:
            parts = list(target.parts) + parts
    return False


def _installed_in(entry: tuple, path: Path) -> bool:
    """Whether inventory row *entry* is installed at or under *path*, by the path discovery found it at."""
    return entry[3] != "entrypoint" and Path(str(entry[4])).is_relative_to(path)


def _deleted_with(found: Path, path: Path) -> bool:
    """Whether deleting the tree at *path* takes the plugin found at *found* away: it is installed in it (a link
    in a category leads out of it), or leads into it (a linked home, category or plugin has two spellings)."""
    place = found.parent.resolve() / found.name  # follows the links on the way to it, not *found* as a link
    return found.is_relative_to(path) or any(each.is_relative_to(path.resolve()) for each in (place, found.resolve()))


def _goes_with(entry: tuple, path: Path) -> bool:
    """``_deleted_with`` for the plugin of inventory row *entry*."""
    return entry[3] != "entrypoint" and _deleted_with(Path(str(entry[4])), path)


def _native_installations(manager, path: Path):
    """Keep the original discovery paths as well as their targets before links break."""
    removed = path.parent.resolve() / path.name
    link_targets: dict[Path, Path | None] = {}
    for key, loaded in manager._plugins.items():
        manifest = loaded.manifest
        # A project scan can rediscover the user's own plugins when the two homes coincide.
        if manifest.source not in {"user", "project"} or manifest.portable or not manifest.path:
            continue
        found = Path(manifest.path)
        # A child can disappear before its category is removed. Keep that owner,
        # but leave missing paths from unrelated installations alone.
        if found.is_dir():
            yield key, loaded, found, found.resolve()
        elif _path_traverses(found, removed, link_targets):
            yield key, loaded, found, None


def _surviving_installation(winners: dict, key: str, target: Path):
    """A matching key alone cannot identify the original installation."""
    manifest = winners.get(key)
    if manifest and manifest.path and Path(manifest.path).resolve() == target:
        return manifest
    return None


def _removed_targets(path: Path, before: dict, installations: list) -> dict[str, Path]:
    """Include loaded children moved out of a category since the last discovery."""
    for key, loaded, _, target in installations:
        if target is None:
            before[key] = loaded.manifest

    removed = path.parent.resolve() / path.name
    link_targets: dict[Path, Path | None] = {}
    targets: dict[str, Path] = {}
    for key, manifest in before.items():
        if manifest.source not in {"user", "project"} or not manifest.path:
            continue
        found = Path(manifest.path)
        if _path_traverses(found, removed, link_targets):
            targets[key] = found.resolve()
    return targets


def _configured_category_keys(path: Path) -> set[str]:
    """Recover exact child keys even after a rescan has dropped a missing child."""
    from hermes_cli.config import load_config
    from hermes_cli.plugin_identity import is_skipped_plugin_dir
    from pm.plugin_declarations import native_manifest_file

    # Discovery descends one level under a manifest-less top-level directory.
    if (path.parent.resolve() != _pc()._plugins_dir().resolve() or not path.is_dir()
            or is_skipped_plugin_dir(path.name) or native_manifest_file(path) is not None
            or (path / "plugin.json").exists()):
        return set()
    config = load_config().get("plugins")
    if not isinstance(config, dict):
        return set()
    keys: set[str] = set()
    for field, kind in (("enabled", list), ("disabled", list), ("entries", dict)):
        values = config.get(field)
        if isinstance(values, kind):
            keys.update(key for key in values if isinstance(key, str))
    return {key for key in keys if key.startswith(path.name + "/") and key.count("/") == 1 and not key.endswith("/")}


def _removed_config_names(
    aliases: set[str], before: dict, targets: dict[str, Path], survivors: dict,
) -> tuple[set[str], frozenset[str]]:
    """Forget lost owners without transferring their activation to another installation."""
    from hermes_cli.plugin_identity import keyed_identity

    for key in targets:
        aliases.update(keyed_identity(key, before[key].name, before))

    # A nested plugin can keep a bare name only if it owned it before removal.
    # An exact key on either side takes precedence over that name.
    keys = before.keys() | survivors.keys()
    keep_disabled: set[str] = set()
    for key, manifest in survivors.items():
        if key in before and (key not in targets or _surviving_installation(survivors, key, targets[key])):
            aliases.difference_update(keyed_identity(key, manifest.name, keys))
        if manifest.source == "bundled":
            # Bundled backends load automatically unless the user opted out.
            keep_disabled.update(keyed_identity(key, manifest.name, survivors))
    return aliases, frozenset(keep_disabled)


def _remove_and_unload(
    path: Path, manifests: list, aliases: set[str], inventory: set[str], *, unlink: bool = False,
) -> tuple[set[str], frozenset[str]]:
    """Unload lost installations and identify the config entries that lost their owners."""
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_discovery import collect_directory_manifests, resolve_manifest_winners

    manager = get_plugin_manager()
    # Keep discovery from replacing an owner between the snapshot and the targeted unload.
    with manager._discovery_lock:
        installations = list(_native_installations(manager, path))
        before = resolve_manifest_winners(manifests)
        targets = _removed_targets(path, before, installations)
        configured = _configured_category_keys(path)
        if unlink:
            path.unlink()
        else:
            _remove_plugin_core(path)
        # A link can cross the removed directory even when both endpoints lie outside it.
        # On Windows a locked directory may remain after removal strips its plugin files.
        lost = [(key, loaded, target) for key, loaded, found, target in installations
                if not found.is_dir() or (not unlink and _deleted_with(found, path))]
        remaining = resolve_manifest_winners(collect_directory_manifests())
        for key, loaded, target in reversed(lost):
            if manager._plugins.get(key) is not loaded:
                continue
            if target is not None and (survivor := _surviving_installation(remaining, key, target)):
                # Keep the instance and track the surviving path for its eventual removal.
                loaded.manifest.path = survivor.path
                loaded.manifest.source = survivor.source
            else:
                manager.unload(key)
        # Never infer a bare alias or take an exact key from a surviving owner.
        aliases.update(configured - before.keys() - remaining.keys())
        aliases, keep_disabled = _removed_config_names(aliases, before, targets, remaining)
        # Entry points and broken installs may only appear in the CLI inventory.
        aliases -= inventory - before.keys()
        return aliases, keep_disabled


def _project_keys(manifests: list, removed: Path | None = None) -> set:
    """Keys of the project plugins, which the inventory does not list, but for those that go with the tree at
    *removed*: in the folder that holds the Hermes home, the project plugins are the user's own."""
    from hermes_cli.plugins_manifest import manifest_key
    return {manifest_key(m) for m in manifests if m.source == "project" and m.path
            and not (removed and _deleted_with(Path(m.path), removed))}


def _refuse_remove_while_running(name: str, path: Path, entries: list, manifests: list) -> None:
    """``PluginRunsProfile`` when a marker names *path* (a plugin, a category folder or a link to either) or
    any plugin in it."""
    _pc()._refuse_while_running_profiles(name, _marker_folder_names(path), action="remove")
    for entry in entries:
        if _goes_with(entry, path):
            itself = Path(str(entry[4])).resolve() == path.resolve()
            _pc()._refuse_while_running_profiles(
                name if itself else entry[5], _marker_names(entry[5], entries, manifests), action="remove")


def _toolset_only_of(key: str, remaining: set) -> str | None:
    """Toolset key of the plugin *key*, unless a loaded plugin among the *remaining* keys has tools in it too."""
    from hermes_cli.plugins import get_plugin_manager
    from tools.registry import registry
    toolset = _pc()._saved_list_toolset_key(key)
    if toolset is None:
        return None
    others = [loaded for other, loaded in list(get_plugin_manager()._plugins.items()) if other in remaining]
    shared = any((tool := registry.get_entry(name)) and tool.toolset == toolset
                 for loaded in others for name in loaded.tools_registered)
    return None if shared else toolset


def _remove_user_plugin(plugins_dir: Path, name: str, target: Path, *, force: bool = False) -> dict[str, Any]:
    """Shared ``remove`` tail for the CLI, the dashboard and the ``plugins.manage`` RPC.

    *target* is the resolved directory; when ``plugins_dir/name`` itself is a symlink only the link
    goes — the tree it points at may be another installed plugin (a dev alias to a sibling checkout),
    and following it deleted that plugin plus its install metadata while the alias stayed dangling.
    Config bookkeeping (aliases, toolset) is gathered before the tree disappears. Raises
    ``PluginRunsProfile`` with nothing changed while the plugin runs a profile elsewhere, unless *force*.
    """
    from hermes_cli.plugins_discovery import collect_directory_manifests
    link = plugins_dir / name.strip("/")
    manifests = collect_directory_manifests()
    entries = _pc()._discover_all_plugins(for_maintenance=True)
    root = plugins_dir.resolve()
    # As discovery spells it: *target* is resolved, but the home may be a link.
    installed = plugins_dir / target.relative_to(root) if target.is_relative_to(root) else target
    if not force:
        _refuse_remove_while_running(name, link if link.is_symlink() else installed, entries, manifests)
    memory_owner = _pc()._selected_memory_owner()
    if link.is_symlink():
        inventory = {e[5] for e in entries if not _installed_in(e, link)}
        aliases, keep_disabled = _remove_and_unload(link, manifests, {link.name}, inventory, unlink=True)
        return {"ok": True, "name": name, **_pc()._forget_plugin_config(
            aliases, memory_owner=memory_owner, keep_disabled=keep_disabled)}
    rows = [e for e in entries if e[3] in ("user", "git")]
    # The exact path first: a linked category lists the same tree again under another key.
    entry = next((e for e in rows if Path(str(e[4])) == installed), None) or next(
        (e for e in rows if Path(str(e[4])).resolve() == target.resolve()), None)
    key = entry[5] if entry else target.name
    # A name shared with a plugin that stays is that plugin's entry when it is its key. A bundled copy this one
    # overrode, or a project copy that overrides it, has the same key, and that entry goes with this one.
    remaining = {e[5] for e in entries if not _goes_with(e, installed) and (e[3] != "bundled" or e[5] != key)}
    remaining |= _project_keys(manifests, installed) - {key}
    aliases = (_pc()._plugin_aliases(key, entries) | {target.name}) - remaining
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
    if toolset_key := _toolset_only_of(key, remaining):
        _pc()._toggle_plugin_toolset(key, enable=False, toolset_key=toolset_key)
    aliases, keep_disabled = _remove_and_unload(target, manifests, aliases, remaining)
    # A project plugin or a fallback for a broken install can win discovery
    # without owning the removed install's exact key in the CLI inventory.
    if entry and key not in remaining:
        aliases.add(key)
    forget_plugin_grants(grant_key)  # a later plugin installed under the same key must not inherit the sign-in
    return {"ok": True, "name": name, **_pc()._forget_plugin_config(
        aliases, memory_owner=memory_owner, mcp_servers=owned_mcp_servers, keep_disabled=keep_disabled)}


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
