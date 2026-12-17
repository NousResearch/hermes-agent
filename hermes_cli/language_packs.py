"""On-demand display-language packs: make the catalog pack for a language available in this profile.

``ensure_language_pack(lang)`` runs before an explicit language switch (``hermes config set
display.language``, the gateway's ``i18n.install``, Desktop's picker), never for listings or reads.
The pack comes only from the reviewed plugin catalog (a non-default entry whose ``provides_locales``
names *lang*; official preferred). An official pack goes through the same pinned, kill-listed, scanned
install path the dashboard uses and is enabled and loaded; a community pack is handed to
``hermes_cli.community_locales`` for a data-only install, so its code never runs. Nothing here accepts
a plugin name or URL. Everything is scoped to the active profile home: the install record,
``plugins.enabled`` and the plugin manager that must end up holding the pack's locale registration.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from agent.i18n import DEFAULT_LANGUAGE
from agent.i18n_layers import normalize_language_id, registered_packs

__all__ = ["LanguagePackError", "ensure_language_pack", "language_pack_entry"]

#: Cross-process wait for another installer of the same pack in the same home.
_LOCK_WAIT_SECONDS = 600.0
_locks: dict[str, tuple[threading.Lock, threading.local]] = {}
_lock_holders_guard = threading.Lock()


class LanguagePackError(RuntimeError):
    """The language pack could not be installed, enabled or loaded; nothing about the switch happened."""


def language_pack_entry(lang: str) -> Optional[Any]:
    """Install exactly the provider the offline picker advertised."""
    from agent.i18n import offered_language_packs
    from hermes_cli.plugin_catalog import entry_from_mapping, get_catalog_dir
    import hermes_yaml

    offer = offered_language_packs().get(lang)
    if offer is None:
        return None
    path = get_catalog_dir() / f"{offer.entry}.yaml"
    entry = entry_from_mapping(hermes_yaml.safe_load(path.read_text(encoding="utf-8-sig")), str(path))
    if not entry or entry.name != offer.entry or entry.tier != offer.tier or lang not in entry.provides_locales:
        raise LanguagePackError("Language catalog changed. Restart Hermes and try again.")
    return entry


def ensure_language_pack(lang: str) -> None:
    """Make the catalog pack for canonical language id *lang* installed, enabled and loaded in this
    profile, then reset the i18n caches so the next read sees it. A no-op for English, for a
    language this process already serves from that pack, and for a language no catalog pack offers
    but some other layer (user overlay) already supplies. Raises :class:`LanguagePackError` on any
    failure; concurrent callers for the same home and language wait for one install."""
    lang_id = normalize_language_id(lang)
    if not lang_id or lang_id == DEFAULT_LANGUAGE:
        return
    entry = language_pack_entry(lang_id)
    if entry is None:
        from agent.i18n import supported_languages
        if lang_id in supported_languages():
            return
        raise LanguagePackError(f"No language pack for '{lang_id}' is available in the plugin catalog.")
    with _install_lock(entry.name):
        if entry.tier == "community":
            # Data-only path: the community pack's locale files, never its plugin code.
            from agent.i18n_layers import overlay_surfaces
            from hermes_constants import get_hermes_home
            from hermes_cli.community_locales import install_locale_data
            from hermes_cli.plugins_cmd_catalog import raise_if_removed
            raise_if_removed(entry.name, entry.repo)
            available = overlay_surfaces(get_hermes_home())
            if not all((lang_id, surface) in available for surface in entry.locale_surfaces):
                install_locale_data(entry, lang_id)
            return
        _ensure_entry(entry, lang_id)


@contextmanager
def _install_lock(entry_name: str) -> Iterator[None]:
    """One installer per (profile home, pack), across threads and processes: one pack serves many
    languages, and a second clone of it would fail on the first one's update lock. The file lock is
    per process (POSIX), so threads here also queue on an in-process lock."""
    from hermes_cli.auth import _file_lock
    from hermes_constants import get_hermes_home

    lock = get_hermes_home() / "cache" / "language-pack-locks" / f"{entry_name}.lock"
    with _lock_holders_guard:
        thread_lock, holder = _locks.setdefault(str(lock), (threading.Lock(), threading.local()))
    with thread_lock, _file_lock(lock, holder, _LOCK_WAIT_SECONDS, f"language pack '{entry_name}' install busy"):
        yield


def _ensure_entry(entry: Any, lang_id: str) -> None:
    installed = _installed_name(entry)
    if installed and _is_enabled(installed):
        if _pack_loaded(installed, lang_id):
            return
        # Installed and enabled here but not loaded in this process (installed by another process,
        # or before this one started): load it now instead of reinstalling.
        _activate(installed)
    else:
        installed = _install_and_enable(entry)
    if not _pack_loaded(installed, lang_id):
        raise LanguagePackError(
            f"The '{entry.name}' plugin is installed but did not register the '{lang_id}' language; "
            "run `hermes plugins list` to see its load error.")
    from agent.i18n import reset_language_cache
    reset_language_cache()


def _installed_name(entry: Any) -> Optional[str]:
    """The manifest name of this home's install of *entry*, read from the installer-owned record."""
    from hermes_cli import plugins_cmd

    target: Optional[Path] = plugins_cmd._catalog_installed_dir(entry.name)
    if target is None:
        return None
    return str(plugins_cmd._read_manifest(target).get("name") or target.name)


def _is_enabled(name: str) -> bool:
    from hermes_cli import plugins_cmd
    return name in plugins_cmd._get_enabled_set()


def _install_and_enable(entry: Any) -> str:
    """Install *entry* at its catalog pin (reusing a placed, not enabled tree) and enable + load it."""
    from hermes_cli.plugins_cmd_install import dashboard_install_plugin

    result = dashboard_install_plugin("", catalog_name=entry.name, force=False, enable=True,
                                      pinned_entry=True, inspected_sha=entry.sha, assume_deps_consent=False)
    if not result.get("ok"):
        raise LanguagePackError(
            f"Could not install the '{entry.name}' language pack: {result.get('error') or 'unknown error'}")
    if not result.get("enabled"):
        raise LanguagePackError(
            f"The '{entry.name}' language pack is installed but disabled in this profile "
            f"(`hermes plugins enable {result.get('plugin_name') or entry.name}`).")
    return str(result["plugin_name"])


def _activate(name: str) -> None:
    from hermes_cli.plugins_activation import activate_plugin_now
    activate_plugin_now(name)


def _pack_loaded(name: str, lang_id: str) -> bool:
    """True when THIS profile's plugin manager loaded *name* without error and the i18n registry holds
    its layer for *lang_id* (the registry is process-wide, so the manager check keeps it profile-bound)."""
    from hermes_cli.plugins import get_plugin_manager

    loaded = next((p for p in get_plugin_manager().list_plugins() if p["name"] == name), None)
    if loaded is None or not loaded["enabled"] or loaded["error"]:
        return False
    source = f"plugin:{name}"
    return any(pack.lang == lang_id and pack.source == source and pack.messages for pack in registered_packs())
