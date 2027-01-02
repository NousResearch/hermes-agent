"""Messaging platforms the curated plugin catalog offers that this home does not provide yet.

``hermes gateway setup``, ``hermes setup gateway``, the dashboard Channels page and the Desktop
Messaging page list the same rows and install a pick through the same path: the catalog install
``hermes plugins install <name>`` uses (pinned commit, kill list, security scan), then enable, so
the platform is configurable the moment the install returns. Only supported entries are offered
here (``official`` / ``verified`` tiers); community platforms, Hermes Labs ones among them (built by
Nous Research, unsupported, possibly out of date), stay in the plugin browser, where their status
is the first thing shown.

Callers bind the owning profile (``_profile_scope`` / ``-p``) before calling; every read and the
install resolve ``get_hermes_home()``. A setup surface outlives the installs it lists: a dashboard
or Desktop backend that loaded plugins before the gateway's background default install finished,
or before another terminal's ``hermes plugins install``, must see that plugin on the next read, so
every read goes through :func:`refresh_platform_plugins` instead of the process-lifetime discovery.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any, Collection, Literal, Optional

from hermes_cli.plugins_activation import activation_hint

_RESTART_HINT = "{name} is installed; restart Hermes to load it in this window."
Badge = Literal["official", "verified"]
_TIER_BADGES: dict[str, Badge] = {"official": "official", "verified": "verified"}
# Why a row cannot install, keyed by the reason code the surfaces translate.
LAZY_OFF = "lazy_installs_off"
BLOCKED_SENTENCES = {
    LAZY_OFF: "security.allow_lazy_installs is off, so Hermes does not install plugins from setup.",
}


@dataclass(frozen=True)
class CatalogPlatform:
    """One not-installed catalog platform row. ``blocked`` is empty when a pick can install it, else
    a :data:`BLOCKED_SENTENCES` key; ``install_command`` is the one command that installs it into
    this home either way."""

    name: str
    title: str
    badge: Badge
    summary: str
    disclosure: str
    blocked: str
    install_command: str

    def to_dict(self) -> dict[str, Any]:
        from hermes_cli.plugin_catalog_presence import first_sentence

        preview = first_sentence(self.disclosure)
        return {**asdict(self), "disclosure": preview, "disclosure_more": self.disclosure[len(preview):].lstrip(),
                "blocked_reason": BLOCKED_SENTENCES.get(self.blocked, "")}


def _full_disclosure(text: str) -> str:
    """Everything after the description's disclosure marker, not only its first sentence. It lives here
    because a process that loaded ``plugin_catalog_presence`` before an update keeps that older copy."""
    from hermes_cli.plugin_catalog_presence import _DISCLOSURE

    match = _DISCLOSURE.search(" ".join(str(text or "").split()))
    return match.group(1) if match else ""


def badge_for(entry: Any) -> Optional[Badge]:
    """The row badge for a catalog entry, or None when this list does not offer it."""
    return _TIER_BADGES.get(entry.tier)


_refresh_lock = threading.Lock()


def refresh_platform_plugins() -> None:
    """Load the bound home's plugins so the platform registry matches its plugin tree now. Discovery
    is cached for the process; a tree that moved since the registry was loaded is rediscovered once,
    and every other read is a stat-cheap signature compare. A registry loaded against the tree as it
    is stays as loaded: a second load would replace the modules of a plugin that runs in this process."""
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    with _refresh_lock:
        manager = get_plugin_manager()
        discover_plugins(force=manager._discovered and manager.tree_changed())


def failed_platform_plugins() -> dict[str, dict[str, Any]]:
    """Platform plugins the bound home loads whose code did not load, by the platform id the loader gives them:
    ``{id: {"missing_module": package or "", "bundled": bool}}``. Nothing registers for them, so a channels page built
    from the registry alone would drop the channel silently. The failure's own text stays in the gateway log: it is
    the plugin's, and can hold a path or a credential."""
    from hermes_cli.plugin_identity import keyed_identity, plugin_listed
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_discovery import _get_disabled_plugins, _get_enabled_plugins
    manager, enabled, disabled = get_plugin_manager(), _get_enabled_plugins(), _get_disabled_plugins()
    plugins = dict(list(manager._plugins.items()))  # a reload in another thread may change it meanwhile
    failed = {}
    for key, plugin in plugins.items():
        manifest = plugin.manifest
        if not plugin.error or manifest.kind != "platform" or not isinstance(manifest.name, str):
            continue
        names, bundled = keyed_identity(key, manifest.name, plugins), manifest.source == "bundled"
        if (bundled or plugin_listed(names, enabled)) and not plugin_listed(names, disabled):
            failed[manager._platform_name_from_manifest(manifest).lower()] = {
                "missing_module": plugin.missing_module, "bundled": bundled}
    return failed


def _mtime_ns(path: Path) -> Optional[int]:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def platform_list_signature(home: Path) -> str:
    """Digest of what a channels page lists for ``home``: platform connect/disconnect/health
    (``gateway_state.json``), a platform plugin installed, removed or replaced (another terminal, the
    background default install, a Plugins-page install), and config.yaml (a plugin enabled, a platform
    toggled elsewhere). Desktop gets it pushed as ``platforms.changed``; the dashboard polls it, so
    both refresh on the same moves. Stat-cheap: no plugin discovery, no catalog read."""
    from hermes_cli.config import platform_manifest_stamp
    parts = (_mtime_ns(home / "gateway_state.json"), _mtime_ns(home / "config.yaml"),
             platform_manifest_stamp(home))
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def installed_catalog_names() -> frozenset[str]:
    """Catalog entries installed into the bound home and enabled, read from the install records
    ``hermes plugins list`` reads, not from what this process loaded: an enabled plugin this process
    cannot import yet (its dependencies arrived in a newer environment) is installed all the same."""
    from hermes_cli.plugins_cmd import (
        PluginOperationError, _get_enabled_set, _plugins_dir, _read_install_metadata, _read_manifest)
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    try:
        keys = list(_read_install_metadata())
    except PluginOperationError:
        return frozenset()
    enabled = _get_enabled_set()
    names = set()
    for key in keys:
        target = _plugins_dir() / key
        record = catalog_install_record(target) if target.is_dir() else None
        if record and {key, target.name, _read_manifest(target).get("name")} & enabled:
            names.add(record["catalog_name"])
    return frozenset(names)


def provided_platforms() -> frozenset[str]:
    """Platform ids and owning plugin names the bound home loads now (built-in or plugin)."""
    from gateway.platform_registry import platform_registry
    refresh_platform_plugins()
    return frozenset(name for entry in platform_registry.all_entries()
                     for name in (entry.name, entry.plugin_name) if name)


def _runs_here(entry: Any) -> bool:
    from hermes_cli.plugins_cmd_catalog import catalog_hermes_error, normalized_platforms
    from hermes_platform.host.facts import os_family
    if entry.platforms and os_family() not in normalized_platforms(entry.platforms):
        return False
    return catalog_hermes_error(entry) is None


def available_catalog_platforms(provided: Optional[Collection[str]] = None) -> list[CatalogPlatform]:
    """Catalog ``category: platform`` entries this list offers that nothing loaded provides, sorted by
    title. A removed (kill-listed) entry, one for another OS or one this Hermes is too old for is left
    out: its install would be refused, and so is an entry installed and enabled here that this process
    has not loaded (:func:`installed_catalog_names`). Never raises; an unreadable catalog lists nothing."""
    from hermes_cli.default_plugins import fetch_allowed
    from hermes_cli.memory_provider_migration import _install_command
    from hermes_cli.plugin_catalog import load_catalog_live, match_removed, resolved_removed_entries
    from hermes_cli.plugin_catalog_presence import first_sentence
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    have = (provided_platforms() if provided is None else frozenset(provided)) | installed_catalog_names()
    entries = [e for e in load_catalog_live() if e.category == "platform" and e.name not in have]
    offered: list[tuple[Any, Badge]] = []
    for entry in entries:
        badge = badge_for(entry)
        if badge is not None:
            offered.append((entry, badge))
    if not offered:
        return []
    removed = resolved_removed_entries()
    blocked = "" if fetch_allowed(home) else LAZY_OFF
    rows = [CatalogPlatform(name=e.name, title=e.title or e.name, badge=badge,
                            summary=first_sentence(e.description), disclosure=_full_disclosure(e.description),
                            blocked=blocked, install_command=_install_command(e.name, home))
            for e, badge in offered
            if not (match_removed(e.name, removed) or match_removed(e.repo, removed)) and _runs_here(e)]
    return sorted(rows, key=lambda row: row.title.lower())


def platforms_of(plugin_name: str) -> list[str]:
    """Platform ids *plugin_name* registered in this process (after its install loaded it)."""
    from gateway.platform_registry import platform_registry
    return [entry.name for entry in platform_registry.all_entries() if entry.plugin_name == plugin_name]


def install_catalog_platform(name: str) -> dict[str, Any]:
    """Install and enable catalog platform *name* into the bound home. ``{"ok": True, "plugin_name",
    "platforms": [ids], "warnings"}`` on success; else ``{"ok": False, "error", "install_command"}``.
    Only a row :func:`available_catalog_platforms` offers installs: a community (Hermes Labs included)
    or unknown name is refused here, never installed past the list's tier rule."""
    from hermes_cli.left_core_migration.migrate import _first_cause
    from hermes_cli.plugins_cmd_install import dashboard_install_plugin

    if (present := _already_installed(name)) is not None:
        return present
    row = next((r for r in available_catalog_platforms() if r.name == name), None)
    if row is None:
        return {"ok": False, "error": f"'{name}' is not a catalog platform this home can add.", "install_command": ""}
    if row.blocked:
        return {"ok": False, "error": BLOCKED_SENTENCES[row.blocked], "install_command": row.install_command}
    result = dashboard_install_plugin("", force=False, enable=True, catalog_name=name)
    if not result.get("ok"):
        # Another installer (the gateway's default install) may have landed it while this one ran.
        return _already_installed(name) or {"ok": False, "error": _first_cause(str(result.get("error") or "")),
                                            "install_command": row.install_command}
    plugin_name = str(result.get("plugin_name") or name)
    refresh_platform_plugins()
    platforms = platforms_of(plugin_name)
    warnings = list(result.get("warnings") or [])
    if not platforms:
        missing = (result.get("activation") or {}).get("missing_dependencies")
        warnings.append(activation_hint(result) if missing else _RESTART_HINT.format(name=plugin_name))
    return {"ok": True, "plugin_name": plugin_name, "platforms": platforms, "warnings": warnings}


def _already_installed(name: str) -> Optional[dict[str, Any]]:
    """The install result for catalog entry *name* when it is already installed and enabled here (a
    page listed it before the background default install finished), else None. ``platforms`` is
    empty when this process cannot load the plugin yet; its card appears after a restart."""
    from hermes_cli.plugins_cmd import _catalog_installed_dir, _read_manifest
    refresh_platform_plugins()
    if name not in installed_catalog_names():
        return None
    target = _catalog_installed_dir(name)
    plugin_name = str((_read_manifest(target).get("name") if target else None) or name)
    platforms = platforms_of(plugin_name)
    warnings = [] if platforms else [_RESTART_HINT.format(name=plugin_name)]
    return {"ok": True, "plugin_name": plugin_name, "platforms": platforms, "warnings": warnings,
            "already_installed": True}
