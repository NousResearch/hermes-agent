"""Plugin discovery: directory scanning, entry-point manifests, and the enable/disable gate.

Split out of :mod:`hermes_cli.plugins`. Names that tests patch on the origin
(``get_bundled_plugins_dir``, ``_env_enabled``) are looked up lazily through it.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.metadata
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from hermes_constants import get_hermes_home
from hermes_cli.config import cfg_get
from hermes_cli.plugin_capabilities import VALID_CAPABILITY_IDS
from hermes_cli.plugin_capabilities import parse_declared_capabilities as _parse_declared_capabilities
from hermes_cli.plugins_manifest import (
    PluginManifest, _detect_kind_from_source, manifest_key, _resolve_module_source,
    parse_manifest_file, portable_plugin_manifest,
)
from hermes_cli.plugin_identity import BUNDLED_OWN_DISCOVERY, is_skipped_plugin_dir, keyed_identity, plugin_listed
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


# Categories that own their own discovery root: an extra path must not smuggle a second registry
# into the general PluginManager surface, so it skips the bundled scan's own set
# (``BUNDLED_OWN_DISCOVERY``). One list, so the two cannot drift.
_CATEGORY_OWNED_KINDS = frozenset({"exclusive", "model-provider"})


def _resolved_or_self(path: Path) -> Path:
    """``Path.resolve()`` that falls back to the given path when the filesystem cannot answer."""
    try:
        return path.resolve()
    except OSError:
        return path


def _is_within_own_root(candidate: Path, own_roots: set) -> bool:
    """True when *candidate* is, contains, or is contained by a root this profile already scans.

    Equality alone is not enough. Listing ``~/.hermes`` as an extra path would re-read
    ``~/.hermes/plugins`` under the ``external`` label, and listing a plugin directory
    inside the user root would scan the same manifest twice.
    """
    return any(
        candidate == root
        or candidate.is_relative_to(root)
        or root.is_relative_to(candidate)
        for root in own_roots
    )


def _get_extra_plugin_paths() -> list[Path]:
    """Read ``plugins.extra_paths`` — plugin roots shared with another Hermes install.

    Relative entries resolve against the Hermes home so a path means the same thing from any
    working directory. Duplicates collapse (``~`` expanded, resolved) and roots this profile
    already scans under their own label are dropped, so listing them here cannot re-read the same
    plugins as ``external``. A missing key yields an empty list: a no-op for configs that never
    set it.
    """
    try:
        from hermes_cli.config import load_config
        raw = cfg_get(load_config(), "plugins", "extra_paths", default=[])
    except Exception:
        # Deliberate boundary: one unreadable config must not take down plugin discovery for
        # every plugin, only skip the extra roots.
        logger.warning("Could not read plugins.extra_paths; ignoring extra plugin roots",
                       exc_info=True)
        return []
    if not isinstance(raw, list):
        logger.warning("plugins.extra_paths must be a list, got %s; ignoring", type(raw).__name__)
        return []
    home = get_hermes_home()
    from hermes_cli import plugins as _origin  # patched names resolve through the origin
    own_roots = {
        _resolved_or_self(home / "plugins"),
        _resolved_or_self(_origin.get_bundled_plugins_dir()),
    }
    # The cwd root is only scanned when project plugins are enabled (see
    # ``collect_directory_manifests``). With them off -- the default -- the cwd root is
    # not one of this profile's plugin roots, so it must not be able to veto an extra
    # path: doing so silently drops every external plugin for a process whose cwd is
    # the parent of the shared tree (e.g. cwd == ~ with the shared tree at ~/.hermes/plugins).
    if _origin._env_enabled("HERMES_ENABLE_PROJECT_PLUGINS"):
        own_roots.add(_resolved_or_self(Path.cwd() / ".hermes" / "plugins"))
    paths: list[Path] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            continue
        candidate = Path(entry.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = home / candidate
        resolved = _resolved_or_self(candidate)
        marker = str(resolved)
        if marker in seen:
            continue
        seen.add(marker)
        if _is_within_own_root(resolved, own_roots):
            logger.warning(
                "Ignoring plugins.extra_paths entry %s: this profile already scans that directory "
                "as its own plugin root", resolved,
            )
            continue
        paths.append(resolved)
    return paths


def scan_external_path(path: Path) -> list[PluginManifest]:
    """Read manifests under one configured ``plugins.extra_paths`` root.

    Two shapes are accepted, mirroring :func:`scan_directory`'s flat form:

    * a collection root holding ``<name>/plugin.yaml`` (or ``<category>/<name>/plugin.yaml``)
    * a single checkout whose own root carries ``plugin.yaml``/``plugin.yml``/``plugin.json``

    Categories that own their own discovery are skipped exactly as the bundled scan skips them,
    so an extra path cannot smuggle a second provider registry into the PluginManager surface.
    """
    if not path.is_dir():
        logger.warning("Configured plugin extra path is not a directory: %s", path)
        return []
    try:
        root_manifest = next((f for f in (path / "plugin.yaml", path / "plugin.yml") if f.exists()), None)
        root_portable = path / "plugin.json"
        has_root_portable = root_portable.exists() or root_portable.is_symlink()
    except OSError as exc:
        logger.warning("Skipping unreadable plugin extra path %s: %s", path, exc)
        return []
    if root_manifest is not None:
        manifest = parse_manifest_file(root_manifest, path, "external", "")
        if manifest is None:
            return []
        if manifest.kind in _CATEGORY_OWNED_KINDS:
            logger.warning(
                "Skipping external plugin '%s' at %s: kind '%s' uses its own discovery root and "
                "cannot be loaded through plugins.extra_paths",
                manifest.name, path, manifest.kind,
            )
            return []
        return [manifest]
    if has_root_portable:
        # A checkout whose own root carries a portable Agent Plugins v1 ``plugin.json``.
        # ``scan_directory`` only looks at child directories, so this shape needs its own
        # branch — without it the root's manifest is silently ignored.
        try:
            manifest = portable_plugin_manifest(path, "external", "")
        except Exception:
            # Deliberate boundary: one unparseable manifest must not hide the other plugins
            # in this root.
            logger.warning("Failed to parse %s", root_portable, exc_info=True)
            return []
        if manifest.kind in _CATEGORY_OWNED_KINDS:
            logger.warning(
                "Skipping external plugin '%s' at %s: kind '%s' uses its own discovery root and "
                "cannot be loaded through plugins.extra_paths",
                manifest.name, path, manifest.kind,
            )
            return []
        return [manifest]
    return scan_directory(path, "external", skip_names=set(BUNDLED_OWN_DISCOVERY))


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
    for extra_root in _get_extra_plugin_paths():
        logger.debug("Scanning extra plugin path: %s", extra_root)
        found = scan_external_path(extra_root)
        logger.debug("  external (%s): %d manifest(s)", extra_root, len(found))
        manifests.extend(found)
    if _origin._env_enabled("HERMES_ENABLE_PROJECT_PLUGINS"):
        project_dir = Path.cwd() / ".hermes" / "plugins"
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
    # A root the user pinned under ``~/.hermes/plugins`` outranks a shared extra path even though
    # the extra path is scanned later: the local override is the more specific intent. Hold
    # extra-path manifests back and apply them only where nothing else won. Purely additive: it
    # touches no bundled/user/project row.
    external_deferred: dict[str, PluginManifest] = {}
    enabled = _get_enabled_plugins()
    disabled = _get_disabled_plugins()
    for manifest in manifests:
        key = manifest_key(manifest)
        if manifest.source == "external":
            prior = external_deferred.get(key)
            if prior is not None and prior.path != manifest.path:
                # Later root wins, matching the user-over-bundled rule; say so because two shared
                # roots disagreeing is usually a config mistake.
                logger.warning(
                    "Plugin '%s' is provided by both %s and %s; the later entry wins",
                    key, prior.path, manifest.path,
                )
            external_deferred[key] = manifest
            continue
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
    for key, manifest in external_deferred.items():
        shadowed = winners.get(key)
        if shadowed is None:
            winners[key] = manifest
            continue
        if shadowed.source != "bundled":
            # A user/project copy is the more specific intent; keep it.
            continue
        # An external manifest naming a bundled key from a *differently named* directory is an
        # impostor, not an override, exactly as for user/project copies above.
        own_dir = Path(manifest.path).name if manifest.path else ""
        bundled_dir = Path(shadowed.path).name if shadowed.path else ""
        if own_dir and bundled_dir and own_dir != bundled_dir:
            logger.warning(
                "Ignoring external plugin at %s: its manifest name '%s' is a bundled plugin's key but "
                "the directory is named '%s'; rename the directory to '%s' to override the bundled plugin",
                manifest.path, key, own_dir, bundled_dir,
            )
            continue
        # An external copy must not displace a bundled plugin that is live right now unless config
        # explicitly selects it: merely adding a shared root (whose plugins are often not enabled in
        # this profile) would otherwise swap out working bundled code.
        if _external_selected(key, manifest, enabled, disabled):
            logger.warning(
                "External plugin '%s' at %s replaces the bundled copy at %s",
                key, manifest.path, shadowed.path,
            )
            winners[key] = manifest
        else:
            logger.info(
                "Keeping bundled plugin '%s': the external copy at %s is not in plugins.enabled",
                key, manifest.path,
            )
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


def _external_selected(
    key: str, manifest: PluginManifest, enabled: Optional[set], disabled: set
) -> bool:
    """True when config selects *manifest*, using the same name matching as :func:`gate_manifest`.

    A key enabled but also disabled counts as not selected: the deny-list wins there too.
    """
    names = keyed_identity(key, manifest.name, frozenset())
    if plugin_listed(names, disabled):
        return False
    return plugin_listed(names, enabled)


@dataclass(frozen=True)
class ManifestGate:
    """Routing verdict for one winning manifest (see :func:`gate_manifest`)."""

    action: str  # "load" (dependency-ordered pass) | "placeholder" | "load_now" | "defer"
    enabled: bool = False
    error: Optional[str] = None
    log: Optional[tuple] = None  # (level, message, *args)


IN_BOTH_LISTS = "listed in both plugins.enabled and plugins.disabled — disabled wins"


def plugins_in_both_lists() -> list[str]:
    """Keys of the plugins the loader skips because both lists name them, by the loader's own
    config read and name matching (path key, bare leaf, manifest name)."""
    winners = resolve_manifest_winners(collect_directory_manifests())
    disabled, enabled = _get_disabled_plugins(), _get_enabled_plugins()
    return [key for key, manifest in winners.items()
            if gate_manifest(manifest, disabled, enabled, frozenset(winners)).error == IN_BOTH_LISTS]


def gate_manifest(
    manifest: PluginManifest, disabled: set[str], enabled: Optional[set[str]], keys=frozenset(),
) -> ManifestGate:
    """Decide how one winning manifest is handled. Gate order matters: legacy relay refusal, explicit disable,
    category-owned kinds (exclusive / model-provider), bundled auto-loads (backend now, platform deferred),
    then ``plugins.enabled`` opt-in (path-derived key or legacy bare name). *keys* are every winner's registry
    key: a list entry that is another winner's exact key never names this one by its manifest name."""
    lookup_key = manifest_key(manifest)
    # Key, manifest name and a left-core plugin's bundled keys: the one rule every list reader shares.
    names = keyed_identity(lookup_key, manifest.name, keys)

    def _placeholder(error: Optional[str], level: int, message: str, *args, enabled: bool = False) -> ManifestGate:
        return ManifestGate("placeholder", enabled=enabled, error=error, log=(level, message, lookup_key, *args))

    # Relay lifecycle is core-owned; an old plugin copy would compete for its registries.
    if names & LEGACY_RELAY_PLUGIN_KEYS:
        error = (
            "removed — Relay lifecycle is owned by Hermes core; configure a standard user or system Relay "
            f"plugins.toml, or use {RELAY_PLUGINS_CONFIG_ENV} for an explicit user-file override"
        )
        return _placeholder(error, logging.WARNING, "Refusing to load removed Hermes Relay plugin '%s'; %s", error)
    if plugin_listed(names, disabled):
        if plugin_listed(names, enabled):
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
    if not plugin_listed(names, enabled):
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
