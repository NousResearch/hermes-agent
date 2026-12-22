"""Plugin discovery: directory scanning, entry-point manifests, and the enable/disable gate.

Split out of :mod:`hermes_cli.plugins`. Names that tests patch on the origin
(``get_bundled_plugins_dir``, ``_env_enabled``) are looked up lazily through it.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.metadata
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

from hermes_constants import get_hermes_home
from hermes_cli.config import cfg_get
from hermes_cli.plugin_capabilities import VALID_CAPABILITY_IDS
from hermes_cli.plugin_capabilities import parse_declared_capabilities as _parse_declared_capabilities
from hermes_cli.plugins_manifest import (
    PluginManifest, _detect_kind_from_source, manifest_key, _resolve_module_source,
    parse_manifest_file, portable_plugin_manifest,
)
from hermes_cli.plugin_identity import (
    BUNDLED_OWN_DISCOVERY, bundled_own_discovery_trees, is_skipped_plugin_dir, keyed_identity, list_names, named_package,
    plugin_listed,
)
from hermes_cli.plugin_naming import NO_ALIASES, AliasUse, NamedPackage, alias_use
from hermes_cli.relay_plugin_cutover import LEGACY_RELAY_PLUGIN_KEYS, RELAY_PLUGINS_CONFIG_ENV

logger = logging.getLogger("hermes_cli.plugins")

ENTRY_POINTS_GROUP = "hermes_agent.plugins"
ENTRY_POINT_CAPABILITIES_GROUP = "hermes_agent.plugin_capabilities"

# Set while a caller reads a profile's config WITHOUT wanting that profile's plugins in this process:
# the multiplex preflight loads a PARKED profile's gateway config for the duplicate-credential guard,
# and ``load_gateway_config`` discovers plugins in the scope it runs under. Importing them runs their
# ``register()`` (threads, DB handles) for a profile the operator took out of the host (#123386).
# A contextvar, not an env flag: it must not leak to other threads or outlive the read.
_discovery_suppressed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "hermes_plugin_discovery_suppressed", default=False)


@contextlib.contextmanager
def suppress_plugin_discovery():
    """``discover_plugins()`` is a no-op inside; the scope's manager stays undiscovered, so the
    first real consumer after the block still loads its plugins."""
    token = _discovery_suppressed.set(True)
    try:
        yield
    finally:
        _discovery_suppressed.reset(token)


def plugin_discovery_suppressed() -> bool:
    return _discovery_suppressed.get()


def _select_entry_point_group(entry_points: Any, group: str) -> list:
    """Return one metadata entry-point group across supported Python APIs."""
    if hasattr(entry_points, "select"):
        return list(entry_points.select(group=group))
    if isinstance(entry_points, dict):
        return list(entry_points.get(group, []))
    return [ep for ep in entry_points if ep.group == group]


def discover_entrypoint_manifests() -> list[PluginManifest]:
    """Return metadata-only manifests for installed entry-point plugins. Kind comes from an import-free source
    scan (memory/model providers route to their own discovery). Capabilities come from the companion
    ``hermes_agent.plugin_capabilities`` group (``<plugin-id>.<capability-id>`` entries pointing at the same
    object), so consent works without importing plugin code. Failures are isolated per entry point."""
    manifests: list[PluginManifest] = []
    try:
        eps = importlib.metadata.entry_points()
        group_eps = _select_entry_point_group(eps, ENTRY_POINTS_GROUP)
        capability_eps = _select_entry_point_group(eps, ENTRY_POINT_CAPABILITIES_GROUP)
    except Exception as exc:
        logger.debug("Entry-point scan failed: %s", exc)
        return manifests
    for ep in group_eps:
        try:
            declared = {d.name for d in capability_eps if d.value == ep.value}
            capabilities = [c for c in VALID_CAPABILITY_IDS if f"{ep.name}.{c}" in declared]
            dist = getattr(ep, "dist", None)
            metadata = getattr(dist, "metadata", None)
            manifests.append(PluginManifest(
                name=ep.name, version=str(getattr(dist, "version", "") or ""),
                description=str(metadata.get("Summary", "") or "") if metadata is not None else "",
                source="entrypoint", path=ep.value, key=ep.name,
                kind=_classify_entrypoint_value_kind(ep.value),
                capabilities=_parse_declared_capabilities(capabilities, ep.name),
            ))
        except Exception as exc:
            logger.debug("Entry-point manifest for %r skipped: %s", getattr(ep, "name", "?"), exc)
    return manifests


def _classify_entrypoint_value_kind(value: str) -> str:
    """Classify an entry-point target by import-free source scan (unresolvable -> standalone)."""
    try:
        module_name = str(value).split(":", 1)[0].strip()
        return (_detect_kind_from_source(_resolve_module_source(module_name)) if module_name else None) or "standalone"
    except Exception:
        return "standalone"


def _get_disabled_plugins() -> set:
    """Read ``plugins.disabled`` — a deny-list that wins over ``plugins.enabled``."""
    try:
        from hermes_cli.config import load_config
        disabled = cfg_get(load_config(), "plugins", "disabled", default=[])
        return set(disabled) if isinstance(disabled, list) else set()
    except Exception:
        return set()


def _get_enabled_plugins() -> Optional[set]:
    """Read the ``plugins.enabled`` allow-list (plugins are opt-in). ``None`` = key missing/malformed ("nothing
    enabled yet"; the first ``migrate_config`` run grandfathers installed user plugins); ``set()`` = explicitly
    empty; else the allow-list."""
    try:
        from hermes_cli.config import load_config
        enabled = cfg_get(load_config(), "plugins", "enabled")
        return set(enabled) if isinstance(enabled, list) else None
    except Exception:
        return None


def plugin_tree_signature() -> tuple:
    """What decides which platform plugins the bound home loads: every user platform manifest
    (added, removed, replaced, edited) and the ``plugins.enabled`` / ``plugins.disabled`` lists.
    Stat-cheap, so a long-lived process compares it instead of loading its plugins again."""
    from hermes_cli.config import platform_manifest_stamp
    enabled = _get_enabled_plugins()
    return (platform_manifest_stamp(), None if enabled is None else frozenset(enabled),
            frozenset(_get_disabled_plugins()))


def scan_directory(
    path: Path, source: str, *, skip_names: Optional[set[str]] = None, prefix: str = "", depth: int = 0
) -> list[PluginManifest]:
    """Read manifests under *path*: flat ``<root>/<name>/plugin.yaml`` (key ``name``) or category
    ``<root>/<cat>/<name>/plugin.yaml`` (key ``cat/name``; a manifest-less directory recurses one level, depth
    capped at two). *skip_names* ignores top-level names; portable ``plugin.json`` packages are accepted
    alongside YAML manifests."""
    manifests: list[PluginManifest] = []
    if not path.is_dir():
        return manifests
    try:
        children = sorted(path.iterdir())
    except OSError as exc:
        logger.warning("Skipping unreadable plugin directory %s: %s", path, exc)
        return manifests
    for child in children:
        if is_skipped_plugin_dir(child.name):
            logger.debug("Skipping %s (dunder or foreign-harness manifest dir)", child)
            continue
        # pathlib.Path.is_dir() swallows OSError, but injected Path-likes
        # and test doubles can still raise. Fail closed per child.
        try:
            if not child.is_dir() or (depth == 0 and skip_names and child.name in skip_names):
                continue
            manifest_file = next((f for f in (child / "plugin.yaml", child / "plugin.yml") if f.exists()), None)
            portable_file = child / "plugin.json"
            has_portable = portable_file.exists() or portable_file.is_symlink()
        except OSError as exc:
            # stat() raises (not "False") on an unsearchable directory — Windows ACLs (WinError 5) or a
            # mode-000 dir; one such plugin must not abort discovery for every other plugin (#111804).
            logger.warning("Skipping unreadable plugin directory %s: %s", child, exc)
            continue
        if manifest_file is not None:
            manifest = parse_manifest_file(manifest_file, child, source, prefix)
            if manifest is not None:
                manifests.append(manifest)
        elif has_portable:
            try:
                manifests.append(portable_plugin_manifest(child, source, prefix))
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", portable_file, exc)
        elif depth >= 1:
            logger.debug("Skipping %s (no plugin.yaml, depth cap reached)", child)
        else:
            sub_prefix = f"{prefix}/{child.name}" if prefix else child.name
            manifests.extend(scan_directory(child, source, prefix=sub_prefix, depth=depth + 1))
    return manifests


def project_plugins_dir() -> Optional[Path]:
    """The project plugins dir discovery reads, ``None`` unless the user opted in."""
    from hermes_cli import plugins as _origin  # patched names resolve through the origin
    return Path.cwd() / ".hermes" / "plugins" if _origin._env_enabled("HERMES_ENABLE_PROJECT_PLUGINS") else None


def collect_directory_manifests(user_home: Optional[Path] = None) -> list[PluginManifest]:
    """Read directory manifests in full-discovery order (bundled top-level, bundled/platforms, user, opt-in
    project) without loading or mutating anything, so startup probes share the exact precedence/containment
    rules of the real discovery sweep. *user_home* (default: the active home) holds the user plugins."""
    from hermes_cli import plugins as _origin  # patched names resolve through the origin
    manifests: list[PluginManifest] = []

    def _scan(label: str, directory: Path, source: str, skip_names: Optional[set[str]] = None) -> None:
        found = scan_directory(directory, source, skip_names=skip_names)
        logger.debug("  %s: %d manifest(s)", label, len(found))
        manifests.extend(found)

    # Excluded bundled top-level categories have their own discovery. ``platforms/`` is an ordinary category
    # dir: the recursion keys its adapters ``platforms/<dir>`` like every other category (``web/firecrawl``),
    # which is the key `hermes plugins enable/disable` and the dashboard write (#27548); the manifest name
    # (``photon-platform``) stays an accepted alias through ``gate_manifest``.
    repo_plugins = _origin.get_bundled_plugins_dir()
    logger.debug("Scanning bundled plugins: %s", repo_plugins)
    _scan("bundled (top-level)", repo_plugins, "bundled", set(BUNDLED_OWN_DISCOVERY))
    user_dir = (user_home or get_hermes_home()) / "plugins"
    logger.debug("Scanning user plugins: %s", user_dir)
    _scan("user", user_dir, "user")
    project_dir = project_plugins_dir()
    if project_dir is not None:
        logger.debug("Scanning project plugins: %s", project_dir)
        _scan("project", project_dir, "project")
    else:
        logger.debug("Project plugins disabled (set HERMES_ENABLE_PROJECT_PLUGINS=1 to enable)")
    return manifests


def resolve_manifest_winners(manifests: list[PluginManifest]) -> dict[str, PluginManifest]:
    """Later sources win on key collision (project > user > bundled): a same-named copy under
    ``~/.hermes/plugins/<name>`` is the documented way to override a bundled plugin, and is logged. A flat
    user/project manifest that claims a bundled key from a *differently named* directory is an impostor, not
    an override (``impostor_dir/plugin.yaml`` with ``name: kanban``): it is skipped with a warning so
    ``hermes plugins enable kanban`` never activates unrelated code under the bundled name."""
    winners: dict[str, PluginManifest] = {}
    for manifest in manifests:
        key = manifest_key(manifest)
        shadowed = winners.get(key)
        if shadowed is not None and shadowed.source == "bundled" and manifest.source in {"user", "project"}:
            own_dir = Path(manifest.path).name if manifest.path else ""
            bundled_dir = Path(shadowed.path).name if shadowed.path else ""
            if own_dir and bundled_dir and own_dir != bundled_dir:
                logger.warning(
                    "Ignoring %s plugin at %s: its manifest name '%s' is a bundled plugin's key but the "
                    "directory is named '%s'; rename the directory to '%s' to override the bundled plugin",
                    manifest.source, manifest.path, key, own_dir, bundled_dir,
                )
                continue
            logger.info("Plugin '%s' at %s (%s) shadows the bundled copy at %s", key, manifest.path,
                        manifest.source, shadowed.path)
        winners[key] = manifest
    return winners


def shadowed_bundled_manifests(
    manifests: list[PluginManifest], winners: Optional[dict[str, PluginManifest]] = None,
) -> dict[str, tuple[PluginManifest, PluginManifest]]:
    """``{key: (winning user/project copy, bundled copy it overrides)}``; *winners* defaults to
    :func:`resolve_manifest_winners` of *manifests*."""
    bundled: dict[str, PluginManifest] = {}
    for manifest in manifests:
        if manifest.source == "bundled":
            bundled.setdefault(manifest_key(manifest), manifest)
    resolved = resolve_manifest_winners(manifests) if winners is None else winners
    return {key: (winner, bundled[key]) for key, winner in resolved.items()
            if winner.source in {"user", "project"} and key in bundled}


@dataclass(frozen=True)
class ManifestGate:
    """Routing verdict for one winning manifest (see :func:`gate_manifest`)."""

    action: str  # "load" (dependency-ordered pass) | "placeholder" | "load_now" | "defer"
    enabled: bool = False
    error: Optional[str] = None
    log: Optional[tuple] = None  # (level, message, *args)


@dataclass(frozen=True)
class AliasScope:
    """What the aliases of the discovered plugins may do in the two plugin lists (:func:`alias_scope`)."""

    packages: tuple[NamedPackage, ...] = ()
    uses: Mapping[str, AliasUse] = field(default_factory=dict)

    def of(self, key: str) -> AliasUse:
        return self.uses.get(key, NO_ALIASES)


def alias_scope(manifests: Iterable[PluginManifest], *lists: Any) -> AliasScope:
    """Judge the aliases *manifests* declare against every name of every plugin: the winners among them plus the
    bundled plugins the general sweep leaves out. Empty, with nothing read, when no entry of *lists*
    (``plugins.enabled`` and ``plugins.disabled``) is a declared alias: bundled plugins declare some, and a start
    whose lists hold none of them must not pay for the comparison. Pass ``True`` for a list read later."""
    manifests = list(manifests)
    declared = frozenset(alias for manifest in manifests for alias in manifest.aliases.names)
    if not declared or not any(entries is True or plugin_listed(declared, entries) for entries in lists):
        return AliasScope()
    winners = resolve_manifest_winners(manifests)
    others = [tree for tree in bundled_own_discovery_trees() if tree.key not in winners]
    keys = {*winners, *(tree.key for tree in others)}
    packages = [
        named_package(key, m.name, keys, Path(m.path) if m.path and m.source != "entrypoint" else None, m.aliases)
        for key, m in winners.items()
    ] + [named_package(tree.key, tree.name, keys, tree.path, tree.aliases) for tree in others]
    return AliasScope(tuple(packages), alias_use(packages))


IN_BOTH_LISTS = "listed in both plugins.enabled and plugins.disabled — disabled wins"


def plugins_in_both_lists() -> list[str]:
    """Keys of the plugins the loader skips because both lists name them, by the loader's own
    config read and name matching (path key, bare leaf, manifest name)."""
    winners = resolve_manifest_winners(collect_directory_manifests())
    disabled, enabled = _get_disabled_plugins(), _get_enabled_plugins()
    scope = alias_scope(winners.values(), disabled, enabled)
    return [key for key, manifest in winners.items()
            if gate_manifest(manifest, disabled, enabled, frozenset(winners), scope.of(key)).error == IN_BOTH_LISTS]


def gate_manifest(
    manifest: PluginManifest, disabled: set[str], enabled: Optional[set[str]], keys=frozenset(),
    aliases: AliasUse = NO_ALIASES,
) -> ManifestGate:
    """Decide how one winning manifest is handled. Gate order matters: legacy relay refusal, explicit disable,
    category-owned kinds (exclusive / model-provider), bundled auto-loads (backend now, platform deferred),
    then ``plugins.enabled`` opt-in (path-derived key or legacy bare name). *keys* are every winner's registry
    key: a list entry that is another winner's exact key never names this one by its manifest name. *aliases* is
    what :func:`alias_scope` lets this manifest's old names do in each list."""
    lookup_key = manifest_key(manifest)
    # Key, manifest name and a left-core plugin's bundled keys: the one rule every list reader shares.
    names = list_names(keyed_identity(lookup_key, manifest.name, keys), aliases)

    def _placeholder(error: Optional[str], level: int, message: str, *args, enabled: bool = False) -> ManifestGate:
        return ManifestGate("placeholder", enabled=enabled, error=error, log=(level, message, lookup_key, *args))

    # Relay lifecycle is core-owned; an old plugin copy would compete for its registries.
    if names.own & LEGACY_RELAY_PLUGIN_KEYS:
        error = (
            "removed — Relay lifecycle is owned by Hermes core; configure a standard user or system Relay "
            f"plugins.toml, or use {RELAY_PLUGINS_CONFIG_ENV} for an explicit user-file override"
        )
        return _placeholder(error, logging.WARNING, "Refusing to load removed Hermes Relay plugin '%s'; %s", error)
    if plugin_listed(names.deny, disabled):
        if plugin_listed(names.deny, enabled):
            # Contradictory config (#131980): the disable wins, but a silent DEBUG skip hides the
            # conflict — the plugin "loads nowhere" while plugins.enabled still lists it. Fail loud.
            return _placeholder(
                IN_BOTH_LISTS,
                logging.WARNING,
                "Plugin '%s' is listed in both plugins.enabled and plugins.disabled; the disable "
                "wins and it will not load — remove it from one of the two lists",
            )
        return _placeholder("disabled via config", logging.DEBUG, "Skipping disabled plugin '%s'")
    # Exclusive plugins (memory providers) have their own activation path; record only.
    if manifest.kind == "exclusive":
        return _placeholder(
            "exclusive plugin — activate via <category>.provider config", logging.DEBUG,
            "Skipping '%s' (exclusive, handled by category discovery)",
        )
    # Model providers load via providers/__init__.py; a second import here would create two ProviderProfile
    # instances and break the bundled-vs-user "last writer wins" override.
    if manifest.kind == "model-provider":
        return _placeholder(
            None, logging.DEBUG, "Skipping '%s' (model-provider, handled by providers/ discovery)", enabled=True)
    if manifest.source == "bundled":
        # Bundled backends auto-load; selection among them is ``<category>.provider`` config.
        if manifest.kind == "backend":
            return ManifestGate("load_now")
        # Bundled platforms register LAZILY: eagerly importing ~20 heavy SDKs added seconds to every `hermes`
        # invocation. A deferred loader keeps every platform available on first use.
        if manifest.kind == "platform":
            return ManifestGate("defer")
    if not plugin_listed(names.allow, enabled):
        return _placeholder(
            f"not enabled in config (run `hermes plugins enable {lookup_key}` to activate)", logging.DEBUG,
            "Skipping '%s' (not in plugins.enabled)",
        )
    if manifest.source != "bundled":
        # The catalog kill list is enforced at install; a plugin recalled AFTER it was installed must not keep
        # loading. Offline check (in-tree list + cached live copy), honours an explicit install-time bypass.
        from hermes_cli.plugins_cmd_catalog import installed_plugin_removal
        removed = installed_plugin_removal(manifest.name, manifest.path)
        if removed is not None:
            error = f"removed from the Hermes plugin catalog: {removed.reason or 'no reason recorded'}"
            return _placeholder(error, logging.WARNING, "Refusing to load plugin '%s' — %s; run `hermes plugins remove`",
                                error)
    return ManifestGate("load")


_warned_alias_entries: set[str] = set()  # alias_entry_notices already logged by this process


def _joined(items: list[str], last: str) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def _waits_for_the_list(manifest: PluginManifest, names: AliasUse, own: frozenset[str], disabled: Any, enabled: Any) -> bool:
    """*manifest*'s plugin is off, and an entry in ``plugins.enabled`` would turn it on."""
    default_on = manifest.kind == "model-provider" or (
        manifest.source == "bundled" and manifest.kind in {"backend", "platform"})
    return not (default_on or plugin_listed(own | names.deny, disabled) or plugin_listed(own | names.allow, enabled))


def alias_entry_notices(winners: Mapping[str, PluginManifest], scope: AliasScope, disabled: Any, enabled: Any) -> list[str]:
    """One sentence per list entry that names a plugin only by an old name, with the name to use instead (the
    registry key, which the commands write and which never means a second plugin).

    Silent about an entry some plugin has as a name of its own: replacing it would change that plugin. Silent too
    about an ambiguous ``plugins.enabled`` entry when every plugin it could mean is on, or off for another reason."""
    own = {key: keyed_identity(key, manifest.name, frozenset(winners)) for key, manifest in winners.items()}
    declared: dict[str, list[str]] = {}
    for key, use in scope.uses.items():
        for alias in use.deny:
            declared.setdefault(alias, []).append(key)
    notices = []
    for alias, keys in sorted(declared.items()):
        keys.sort()
        found = [key for key in keys if key in winners]
        if not found or any(alias in own[key] for key in found) or any(
                alias in package.accepted for package in scope.packages if package.key not in keys):
            continue
        old_name = f"lists '{alias}', an old name of"
        both, choice = _joined(keys, "and"), _joined([f"'{key}'" for key in keys], "or")
        if len(keys) == 1:
            notices += [f"plugins.{name} {old_name} plugin {both}; use {choice}"
                        for name, entries in (("enabled", enabled), ("disabled", disabled))
                        if plugin_listed(frozenset({alias}), entries)]
            continue
        if plugin_listed(frozenset({alias}), enabled) and any(
                _waits_for_the_list(winners[key], scope.of(key), own[key], disabled, enabled) for key in found):
            nobody = "neither" if len(keys) == 2 else "none of them"
            notices.append(f"plugins.enabled {old_name} {both}, so it turns on {nobody}. "
                           f"Use the name of the one you mean: {choice}")
        if plugin_listed(frozenset({alias}), disabled):
            notices.append(f"plugins.disabled {old_name} {both}; it keeps them off. To turn off only one, use {choice}")
    return notices


def warn_alias_entries(winners: Mapping[str, PluginManifest], scope: AliasScope, disabled: Any, enabled: Any) -> None:
    """Log :func:`alias_entry_notices`, each once per process."""
    for notice in alias_entry_notices(winners, scope, disabled, enabled):
        if notice not in _warned_alias_entries:
            _warned_alias_entries.add(notice)
            logger.warning("%s", notice)
