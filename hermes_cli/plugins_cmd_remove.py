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


def _declared_web_backends(plugin_dir: Path) -> set[str]:
    names = _pc()._read_manifest(plugin_dir).get("provides_web_providers")
    if not isinstance(names, list):
        return set()
    return {name.strip().lower() for name in names if isinstance(name, str) and name.strip()}


def _web_backend_declarations(manifests: list, removed: Path) -> list[tuple[Path, set[str]]]:
    """Snapshot declarations before removal, preserving each discovered path."""
    declarations: list[tuple[Path, set[str]]] = []
    removed = removed.parent.resolve() / removed.name
    # Shared prefixes need only one metadata check across all manifests.
    link_targets: dict[Path, Path | None] = {}
    for manifest in manifests:
        if manifest.path:
            found = Path(manifest.path)
            # Follow intermediate links without importing plugins. An unrelated
            # link, including HERMES_HOME itself, does not justify discovery.
            if not _path_traverses(found, removed, link_targets):
                continue
            if names := _declared_web_backends(found):
                declarations.append((found, names))
    return declarations


def _lost_web_backends(
    names: set[str], active: set[str], aliases: set[str], keep_disabled: frozenset[str],
) -> set[str]:
    if not names:
        return names
    from hermes_cli.plugins_discovery import (
        _get_disabled_plugins, _get_enabled_plugins, collect_directory_manifests,
        gate_manifest, resolve_manifest_winners,
    )
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER

    # Rescan metadata after removal: a bundled copy may become visible, and a
    # project plugin or another symlink may still supply the selected provider.
    remaining = {NOUS_MANAGED_PROVIDER}
    winners = resolve_manifest_winners(collect_directory_manifests())
    disabled, enabled = _get_disabled_plugins(), _get_enabled_plugins()
    # Match the activation lists _forget_plugin_config will persist. Otherwise
    # a removed key may enable a surviving duplicate through its manifest name.
    disabled -= aliases - keep_disabled
    if enabled is not None:
        enabled -= aliases
    keys = frozenset(winners)
    for manifest in winners.values():
        if not manifest.path:
            continue
        declared = names & _declared_web_backends(Path(manifest.path))
        # Preserve dormant settings. A disabled duplicate cannot take over a working selection.
        if declared & active and gate_manifest(manifest, disabled, enabled, keys).action == "placeholder":
            declared -= active
        remaining.update(declared)
    return names - remaining


def _registered_web_backends() -> list[tuple[Path | None, set[str]]]:
    """Snapshot active provider IDs and their owners' discovered paths."""
    from hermes_cli.plugins import discover_plugins, get_plugin_manager, settled_plugin_registrations

    # Entry points and native plugins need not declare their providers. Load only
    # enabled plugins through normal discovery, including in a fresh CLI process.
    discover_plugins()
    owners: list[tuple[Path | None, set[str]]] = []
    with settled_plugin_registrations():
        manager = get_plugin_manager()
        for key, registrations in manager._ownership_ledger.items():
            loaded = manager._plugins.get(key)
            if loaded is None or not loaded.enabled:
                continue
            providers = {reg.key.strip().lower() for reg in registrations
                         if reg.active and reg.kind == "web_search_provider"}
            if not providers:
                continue
            manifest = loaded.manifest
            path = Path(manifest.path) if manifest.source != "entrypoint" and manifest.path else None
            owners.append((path, providers))
    return owners


def _web_backends_after_removal(
    declarations: list[tuple[Path, set[str]]], registrations: list[tuple[Path | None, set[str]]],
    aliases: set[str], keep_disabled: frozenset[str],
) -> set[str]:
    """Find declared providers that disappeared, accounting for surviving registrations."""
    # Keep the original paths: resolve() hides intermediate links, and unlinking
    # a category alias must not make its direct installation count as removed.
    # Check plugin files too: Windows may leave a stripped directory behind.
    def available(path: Path) -> bool:
        return any((path / name).is_file() for name in ("plugin.yaml", "plugin.yml", "plugin.json", "__init__.py"))

    removed = {name for path, names in declarations if not available(path) for name in names}
    active: set[str] = set()
    surviving: set[str] = set()
    for path, names in registrations:
        if path is None or available(path):
            surviving.update(names)
        else:
            active.update(names)
    return _lost_web_backends(removed - surviving, active, aliases, keep_disabled)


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
    unlink = link.is_symlink()
    removal_path = link if unlink else installed
    if not force:
        _refuse_remove_while_running(name, removal_path, entries, manifests)
    memory_owner = _pc()._selected_memory_owner()
    web_declarations = _web_backend_declarations(manifests, link if unlink else target.resolve())
    web_registrations = _registered_web_backends() if web_declarations else []

    def finish(
        aliases: set[str], keep_disabled: frozenset[str] = frozenset(), mcp_servers: set[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        clear_memory, memory_disabled = _pc()._memory_after_removal(memory_owner, aliases)
        keep_disabled |= memory_disabled
        return {"ok": True, "name": name, **_pc()._forget_plugin_config(
            aliases, mcp_servers, clear_memory=clear_memory, keep_disabled=keep_disabled,
            web_backends=_web_backends_after_removal(web_declarations, web_registrations, aliases, keep_disabled),
        )}

    if unlink:
        remaining = {e[5] for e in entries if not _installed_in(e, link)}
        remaining |= _project_keys(manifests) - {e[5] for e in entries if _installed_in(e, link)}
        aliases = {link.name} - remaining
        removed_web_keys = {e[5] for e in entries if _installed_in(e, link) and "/" not in e[5]}
        link.unlink()
        if web_declarations:
            from hermes_cli.plugins_discovery import discover_entrypoint_manifests, resolve_manifest_winners
            # A renamed link may own a different top-level key. Forget it only
            # when no surviving copy still wins that key after unlinking.
            surviving_keys = set(resolve_manifest_winners(collect_directory_manifests()))
            surviving_keys.update(manifest.name for manifest in discover_entrypoint_manifests())
            aliases |= removed_web_keys - surviving_keys
        return finish(aliases)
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
    _remove_plugin_core(target)
    forget_plugin_grants(grant_key)  # a later plugin installed under the same key must not inherit the sign-in
    return finish(aliases, mcp_servers=owned_mcp_servers)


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
