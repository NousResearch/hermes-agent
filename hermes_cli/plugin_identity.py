"""Plugin identity: which plugin a ``plugins.enabled`` / ``plugins.disabled`` entry names.

ONE rule for every reader of those lists: the loader's gate (``plugins_discovery.gate_manifest``), PM's
dependency selection (``pm.plugins_state``), the default-plugin installer (``default_plugins._settled``),
the left-core migration's notices and installers, and ``hermes plugins`` status all ask
:func:`plugin_listed` about a plugin's :func:`plugin_identity`.

A plugin's identity is its registry key (:func:`tree_key`: path-derived ``<category>/<dir>``, or the manifest
name for a flat tree), its manifest ``name:`` and, for a plugin that left core, the bundled key and manifest
name core shipped it under (``left_core_migration.legacy_plugin_keys``). An entry names the plugin exactly when
it is one of those strings: no case folding, no bare leaf of a nested key (``team/qqbot`` is not ``qqbot``),
and a blank entry names nothing. The old names a manifest declares (``aliases.names``) come on top, as two sets
because the two lists treat a name that could mean two plugins differently (``plugin_naming.alias_use``; per
tree: :class:`ListNames`). A reader that starts from a config entry resolves the installed tree first
(:func:`installed_trees`, discovery's walk) and asks about THAT tree's identity, so a fork or a nested copy is
judged by its own names, as the loader judges it.

Import-light on purpose: PM's isolated runtime reads selections through here without the agent's packages.
"""

from __future__ import annotations

import contextvars
import json
import os
import stat
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional

from hermes_cli.plugin_naming import (
    NO_ALIASES, AliasUse, NamedPackage, PluginAliases, alias_use, parse_native_aliases, parse_portable_aliases,
)

# Per-harness manifest directories plugin repos ship for OTHER agent harnesses (e.g. obra/superpowers keeps one
# plugin.json per harness). Their plugin.json is not an Agent Plugins v1 manifest and can never validate, so
# parsing it on every discovery pass only spams warnings (#101962).
_FOREIGN_HARNESS_MANIFEST_DIRS = frozenset({
    ".claude-plugin", ".codex-plugin", ".cursor-plugin", ".devin-plugin", ".kimi-plugin",
})
# An installer's staging copy beside the plugins it replaces (``plugins_cmd_install``): read as a category, it
# would answer to the plugin's own name mid-install.
_STAGING_PREFIXES = (".install-", ".update-")


def is_skipped_plugin_dir(name: str) -> bool:
    """True for directory names discovery never treats as plugins. Cache/dunder dirs (__pycache__,
    __MACOSX__, …) can raise PermissionError when walked and take down every later tool call
    (#86996); foreign-harness dirs hold another tool's manifest convention; staging dirs are transient."""
    return ((name.startswith("__") and name.endswith("__")) or name in _FOREIGN_HARNESS_MANIFEST_DIRS
            or name.startswith(_STAGING_PREFIXES))


def tree_key(prefix: str, dir_name: str, manifest_name: str) -> str:
    """Registry key of a plugin tree: ``<prefix>/<dir>`` under a category dir, else its manifest name."""
    return f"{prefix}/{dir_name}" if prefix else manifest_name


def plugin_identity(key: str, name: str = "") -> frozenset[str]:
    """Every entry that names the plugin with registry *key* and manifest *name* (default: the key)."""
    from hermes_cli.left_core_migration import legacy_plugin_keys
    return frozenset(n for n in (key, name or key, *legacy_plugin_keys(key)) if isinstance(n, str) and n.strip())


def manifest_identity(manifest) -> frozenset[str]:
    """:func:`plugin_identity` of a discovered manifest."""
    return plugin_identity(manifest.key or manifest.name, manifest.name)


def keyed_identity(key: str, name: str, keys) -> frozenset[str]:
    """:func:`plugin_identity`, except a manifest *name* that is another loaded plugin's exact registry key (one
    of *keys*) names only that plugin: ``my-provider`` selects the flat ``my-provider``, never also a nested
    ``REPO/plugin`` whose manifest merely declares ``name: my-provider``."""
    return plugin_identity(key, name if not name or name == key or name not in keys else key)


def plugin_listed(identity: frozenset[str], entries: Any) -> bool:
    """A ``plugins.enabled`` / ``plugins.disabled`` value (a list; anything else lists nothing) names the
    plugin with *identity*."""
    return isinstance(entries, (list, tuple, set, frozenset)) and any(
        isinstance(entry, str) and entry in identity for entry in entries)


@dataclass(frozen=True)
class ListNames:
    """The entries that name one installed plugin: ``allow`` in ``plugins.enabled``, ``deny`` in
    ``plugins.disabled``. Both hold ``own``, its :func:`keyed_identity`, and differ only by its aliases."""

    own: frozenset[str]
    allow: frozenset[str]
    deny: frozenset[str]


def list_names(own: frozenset[str], aliases: AliasUse = NO_ALIASES) -> ListNames:
    """:class:`ListNames` of a plugin with the exact names *own* and *aliases*."""
    return ListNames(own, own | aliases.allow, own | aliases.deny)


def _dashboard_name(tree: Path) -> str:
    """The name *tree*'s ``dashboard/manifest.json`` gives it (default: its dir), ``""`` without a readable one."""
    try:
        # Hardly any plugin has the file and every alias comparison asks all of them: no Path objects for a miss.
        with open(os.path.join(tree, "dashboard", "manifest.json"), encoding="utf-8-sig") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return ""
    name = data.get("name", tree.name) if isinstance(data, dict) else ""
    return name if isinstance(name, str) else ""


def named_package(key: str, name: str, keys, tree: Optional[Path], aliases: PluginAliases) -> NamedPackage:
    """The plugin at *tree* (``None`` for a pip plugin) as :func:`plugin_naming.alias_use` compares it: with every
    name some list reader takes for it. ``model-providers/<dir>`` is left out: an alias cannot hold a ``/``."""
    other = {tree.name, _dashboard_name(tree)} - {""} if tree is not None else set()
    leaf = {key.rsplit("/", 1)[-1]} if isinstance(key, str) else set()
    return NamedPackage(key, name, keyed_identity(key, name, keys) | other | leaf, aliases)


class _Declared(NamedTuple):
    """What a manifest says about its plugin's names; ``name`` as :func:`_manifest_name` returns it."""

    name: Optional[str]
    aliases: PluginAliases = PluginAliases()


# Manifest file -> (utils.file_cache_version, name and aliases) of each native manifest this process parsed.
# Every selection read walks every home's plugins dir, and each flat tree there makes _winners walk the whole
# bundled set: re-parsing the same unchanged YAML once per home made each PM request O(homes x bundled manifests), and a
# default-plugins pass (two requests per install, one install per home) quadratic in the profile count. A changed
# file has a new version, so it is read again.
_MANIFEST_NAMES: dict[Path, tuple[tuple, _Declared]] = {}
_MANIFEST_NAMES_MAX = 4096


def _native_manifest_names(manifest_file: Path, child: Path) -> _Declared:
    """``name:`` of the native manifest *manifest_file* (default: *child*'s dir name) and its aliases; the name is
    ``None`` when malformed."""
    from pm.plugin_declarations import read_native_manifest
    from utils import file_cache_version
    try:
        signature = file_cache_version(manifest_file)
    except OSError as exc:
        raise ValueError(f"could not read plugin manifest: {manifest_file}") from exc
    cached = _MANIFEST_NAMES.get(manifest_file)
    if cached is not None and cached[0] == signature:
        return cached[1]
    try:
        manifest = read_native_manifest(manifest_file)
        declared = _Declared(str(manifest.get("name", child.name)), parse_native_aliases(manifest).aliases)
    except ValueError as exc:
        if isinstance(exc.__cause__, OSError):
            raise
        declared = _Declared(None)  # malformed: discovery warns and skips it
    if len(_MANIFEST_NAMES) >= _MANIFEST_NAMES_MAX:
        _MANIFEST_NAMES.clear()
    _MANIFEST_NAMES[manifest_file] = (signature, declared)
    return declared


def _manifest_name(child: Path) -> Optional[str]:
    """The ``name:`` discovery gives the tree at *child* (``plugin.yaml``, else portable ``plugin.json``), ``""``
    when it has neither manifest, ``None`` when its manifest is not a plugin discovery loads. Raises
    ``ValueError`` on an unreadable tree."""
    return _manifest_names(child).name


def declared_aliases(tree: Path) -> PluginAliases:
    """The aliases the manifest at *tree* declares; none when it has no manifest that can be read."""
    try:
        return _manifest_names(tree).aliases
    except (OSError, ValueError):
        return PluginAliases()


def _manifest_names(child: Path) -> _Declared:
    """:func:`_manifest_name` of the tree at *child*, with the aliases the same manifest declares."""
    from pm.plugin_declarations import native_manifest_file
    manifest_file = native_manifest_file(child)
    if manifest_file is not None:
        return _native_manifest_names(manifest_file, child)
    portable = child / "plugin.json"
    try:
        if not (portable.exists() or portable.is_symlink()):
            return _Declared("")
        data = json.loads(portable.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"could not read plugin manifest: {portable}") from exc
    except ValueError:
        return _Declared(None)
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name:
        return _Declared(None)
    return _Declared(name, parse_portable_aliases(data).aliases)


class _Tree(NamedTuple):
    """One plugin tree of :func:`_walk`."""

    path: Path
    key: str
    name: str
    aliases: PluginAliases


def _walk(path: Path, prefix: str = "", depth: int = 0, *, skip_names: frozenset = frozenset(),
          only_names: Optional[frozenset] = None, unreadable: Optional[list] = None) -> Iterator[_Tree]:
    """Every plugin tree in discovery's order and nesting (``plugins_discovery.scan_directory``:
    a manifest-less dir at the top recurses once as a category). *skip_names* and *only_names* pick among the top
    dirs. A folder discovery cannot read is skipped as discovery skips it, and noted in *unreadable*: only a reader
    that selects it may refuse
    (``pm.workspace.selected_plugin_dir``). Raises ``ValueError`` when *path* itself cannot be listed."""
    try:
        children = sorted(path.iterdir())
    except FileNotFoundError:
        return
    except OSError as exc:
        if depth:
            if unreadable is not None:
                unreadable.append(path)
            return
        raise ValueError(f"could not inspect plugin directory: {path}") from exc
    for child in children:
        if is_skipped_plugin_dir(child.name) or (depth == 0 and (
                child.name in skip_names or (only_names is not None and child.name not in only_names))):
            continue
        try:
            if not stat.S_ISDIR(child.stat().st_mode):
                continue
            name, aliases = _manifest_names(child)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            if unreadable is not None:
                unreadable.append(child)
            continue
        if name:
            yield _Tree(child, tree_key(prefix, child.name, name), name, aliases)
        elif name == "" and depth == 0:
            yield from _walk(child, tree_key(prefix, child.name, child.name), depth + 1, unreadable=unreadable)


# Bundled top-level dirs with their own discovery (memory providers, context engines, ...): never plugins of the
# general sweep (``plugins_discovery.collect_directory_manifests``).
BUNDLED_OWN_DISCOVERY = frozenset({
    "memory", "context_engine", "model-providers", "cron_providers", "computer_use", "config_backends",
    "secret_store",
})


def bundled_plugins_dir() -> Path:
    """Bundled ``plugins/`` dir: ``HERMES_BUNDLED_PLUGINS`` (Nix wrapper / packaged installs, read-only store
    paths) first, else the in-repo path. Stdlib only, so PM's isolated runtime resolves it too."""
    from hermes_cli._startup_fast import project_root_str
    return Path(os.getenv("HERMES_BUNDLED_PLUGINS") or Path(project_root_str()) / "plugins")


# Set inside :func:`one_bundled_walk`: the walk that block's reads share, once one of them took it.
_BUNDLED_WALK: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("bundled_walk", default=None)


@contextmanager
def one_bundled_walk() -> Iterator[None]:
    """Inside this block the bundled plugins dir is walked at most once. A read of every home's selection
    (``pm.plugins_state.enabled_selection``) judges each home's flat trees against the bundled set; walking it
    again per home made every PM request O(homes x bundled dirs)."""
    token = _BUNDLED_WALK.set({}) if _BUNDLED_WALK.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _BUNDLED_WALK.reset(token)


def _bundled_dirs() -> dict[str, str]:
    """Registry key -> directory name of every bundled plugin the general sweep reads."""
    shared = _BUNDLED_WALK.get()
    if shared is not None and "dirs" in shared:
        return shared["dirs"]
    try:
        found = _walk(bundled_plugins_dir(), skip_names=BUNDLED_OWN_DISCOVERY)
        dirs = {tree.key: tree.path.name for tree in found}
    except ValueError:
        dirs = {}  # discovery reads no bundled plugin from an unlistable dir either
    if shared is not None:
        shared["dirs"] = dirs
    return dirs


def _all_bundled_trees() -> list[_Tree]:
    """Every bundled plugin, the folders with their own discovery included. An alias is compared with all of them:
    their loaders read the same two lists."""
    shared = _BUNDLED_WALK.get()
    if shared is not None and "trees" in shared:
        return shared["trees"]
    try:
        trees = list(_walk(bundled_plugins_dir()))
    except ValueError:
        trees = []
    if shared is not None:
        shared["trees"] = trees
    return trees


def bundled_own_discovery_trees() -> list[_Tree]:
    """The bundled plugins the general sweep leaves out (:data:`BUNDLED_OWN_DISCOVERY`). The loader asks at every
    start and has the manifests of the others, so those are not read again here."""
    root = bundled_plugins_dir()
    if _BUNDLED_WALK.get() is None:
        try:
            return list(_walk(root, only_names=BUNDLED_OWN_DISCOVERY))
        except ValueError:
            return []
    return [tree for tree in _all_bundled_trees() if tree.path.relative_to(root).parts[0] in BUNDLED_OWN_DISCOVERY]


def _winners(plugins_dir: Path, unreadable: Optional[list] = None) -> dict[str, _Tree]:
    """Registry key -> tree of every user tree discovery loads from *plugins_dir*, by
    ``resolve_manifest_winners``' rule: on a key collision the later tree wins, and a flat tree claiming a bundled
    plugin's key from a differently named directory is an impostor, skipped."""
    winners: dict[str, _Tree] = {}
    bundled: Optional[dict[str, str]] = None
    for tree in _walk(Path(plugins_dir), unreadable=unreadable):
        if "/" not in tree.key:  # a flat tree's key is its manifest name: it may claim a bundled one
            bundled = _bundled_dirs() if bundled is None else bundled
            if tree.key in bundled and bundled[tree.key] != tree.path.name:
                continue
        winners[tree.key] = tree
    return winners


def _alias_uses(winners: dict[str, _Tree], *, pip_keys: Iterable[str] = (),
                project: Optional[dict[str, _Tree]] = None) -> dict[Path, AliasUse]:
    """Tree -> :class:`AliasUse` of the home's *winners* and of every bundled plugin none of them overrides.
    *pip_keys* and *project* are the plugins only the loader knows; a project plugin overrides as it does there."""
    home = {tree.key: tree for tree in _all_bundled_trees()} | winners
    trees = home | (project or {})
    keys = {*trees, *pip_keys}
    packages = [named_package(tree.key, tree.name, keys, tree.path, tree.aliases) for tree in trees.values()]
    packages += [named_package(key, key, keys, None, PluginAliases()) for key in keys - trees.keys()]
    return {home[key].path: use for key, use in alias_use(packages).items() if key in home}


def _any_alias(trees: Iterable[_Tree]) -> bool:
    return any(tree.aliases.names for tree in trees)


def home_alias_uses(plugins_dir: Path) -> dict[Path, AliasUse]:
    """Tree -> :class:`AliasUse` for the plugins installed in *plugins_dir*; empty, without reading the bundled
    ones, when none of them declares an alias or the folder cannot be listed."""
    try:
        winners = _winners(plugins_dir)
    except ValueError:
        return {}
    return _alias_uses(winners) if _any_alias(winners.values()) else {}


def _project_winners(project_dir: Optional[Path]) -> dict[str, _Tree]:
    try:
        return _winners(project_dir) if project_dir is not None else {}
    except ValueError:
        return {}  # discovery reads no plugin from an unlistable dir either


def project_plugin_keys(project_dir: Optional[Path]) -> frozenset[str]:
    """Registry keys of the plugins in *project_dir* (``plugins_discovery.project_plugins_dir``)."""
    return frozenset(_project_winners(project_dir))


def tree_alias_use(plugins_dir: Path, tree: Path, *, staged: Optional[Path] = None, pip_keys: Iterable[str] = (),
                   project_dir: Optional[Path] = None) -> AliasUse:
    """:class:`AliasUse` of one plugin of the home with *plugins_dir*: a tree in it, or a bundled one. *staged* is
    the tree about to be published at *tree*, read in its place. Reads other plugins only when it has an alias.
    A caller that must agree with the loader of this process also passes what only the loader sees: the keys of
    the pip plugins and the project plugins dir."""
    tree = Path(tree)
    try:
        declared = _manifest_names(staged or tree)
        if not declared.name or not declared.aliases.names:
            return NO_ALIASES
        winners = _winners(plugins_dir)
    except (OSError, ValueError):
        return NO_ALIASES
    if staged is not None:
        winners = {key: found for key, found in winners.items() if found.path != tree}
        prefix = "" if tree.parent == Path(plugins_dir) else tree.parent.name
        new = _Tree(tree, tree_key(prefix, tree.name, declared.name), declared.name, declared.aliases)
        winners[new.key] = new
    return _alias_uses(winners, pip_keys=pip_keys, project=_project_winners(project_dir)).get(tree, NO_ALIASES)


def installed_trees(plugins_dir: Path, unreadable: Optional[list] = None) -> dict[Path, ListNames]:
    """Every plugin tree discovery loads from the user plugins dir *plugins_dir* (:func:`_winners`), with the
    entries that name it. A folder it cannot read is left out, as discovery leaves it out, and noted in
    *unreadable*. A nested tree's manifest name that is another plugin's exact key, user or bundled, is not its
    name (:func:`keyed_identity`)."""
    winners = _winners(plugins_dir, unreadable)
    keys: set[str] = set(winners)
    if any(tree.name != key and tree.name not in keys for key, tree in winners.items()):
        keys |= set(_bundled_dirs())  # only a nested tree's name can collide with a bundled key
    uses = _alias_uses(winners) if _any_alias(winners.values()) else {}
    return {tree.path: list_names(keyed_identity(key, tree.name, keys), uses.get(tree.path, NO_ALIASES))
            for key, tree in winners.items()}


def registry_key(plugins_dir: Path, tree: Path) -> str:
    """The registry key discovery gives *tree* under *plugins_dir* (unique per loaded tree), ``""`` for a tree
    it does not load."""
    return next((key for key, found in _winners(plugins_dir).items() if found.path == Path(tree)), "")


def _same_dir(path: Path, tree: Path) -> bool:
    """*path* is the directory *tree* (``os.path.samefile``: a case-insensitive filesystem's other spelling too)."""
    try:
        return path == tree or os.path.samefile(path, tree)
    except OSError:
        return False


def path_tree(plugins_dir: Path, entry: str, trees: dict[Path, ListNames], *,
              installing: Optional[Path] = None) -> Optional[tuple[Path, ListNames]]:
    """``(tree, names)`` of the dir in *plugins_dir* that *entry* selects by its path, for a dir discovery loads
    no plugin from (a manifest-less tree, or the install in flight at that path; *trees* are the ones it does
    load): the home's own ``<entry>`` first, then the dir of the catalog plugin a core-era key names
    (``google_meet`` -> ``google-meet``). Each answers to the name of its path (:func:`plugin_identity`), so the
    home's own ``<entry>`` beats the alias and is never turned off by the catalog plugin's names. ``None`` when
    neither is there, or *entry* is not a relative path inside *plugins_dir*."""
    from hermes_cli.left_core_migration import legacy_plugin_alias
    if not entry.strip() or Path(entry).is_absolute() or ".." in Path(entry).parts:
        return None
    alias = legacy_plugin_alias(entry)
    for relative in (entry, *([alias] if alias else [])):
        candidate = Path(plugins_dir) / relative
        if installing is not None and candidate.resolve() == Path(installing).resolve():
            return candidate, list_names(plugin_identity(relative, entry if relative == entry else ""))
        if any(_same_dir(candidate, tree) for tree in trees):
            continue  # a plugin discovery loads: it answers to its own names, not its path
        try:
            present = stat.S_ISDIR(candidate.stat().st_mode)
        except FileNotFoundError:
            present = False
        except OSError as exc:
            raise ValueError(f"could not inspect plugin directory: {candidate}") from exc
        if present:
            return candidate, list_names(plugin_identity(relative, entry if relative == entry else ""))
    return None


def tree_names(plugins_dir: Path, tree: Path, *, default: str = "") -> ListNames:
    """:class:`ListNames` of the installed *tree* under *plugins_dir*. A tree discovery does not load (no manifest
    yet, an unreadable dir) has no loader verdict to agree with: it answers to its dir name (the name its manifest
    would default to) and *default*, the catalog name it was installed under."""
    try:
        found = installed_trees(plugins_dir).get(Path(tree))
    except ValueError:
        found = None
    if found is not None:
        return found
    return list_names(plugin_identity(Path(tree).name) | (plugin_identity(default) if default else frozenset()))


def tree_identity(plugins_dir: Path, tree: Path, *, default: str = "") -> frozenset[str]:
    """The exact names in :func:`tree_names`, for a reader that wants no aliases."""
    return tree_names(plugins_dir, tree, default=default).own
