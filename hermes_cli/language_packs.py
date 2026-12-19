"""On-demand display-language packs: make the catalog pack for a language available in this profile.

``ensure_language_pack(lang)`` runs before an explicit language switch (``hermes config set
display.language``, the gateway's ``i18n.install``, Desktop's picker), never for listings or reads.
The pack comes only from the reviewed plugin catalog (a non-default entry whose ``provides_locales``
names *lang*; official preferred). An official pack goes through the same pinned, kill-listed, scanned
install path the dashboard uses and is enabled and loaded — unless a native build staged that official
pack's data (``agent.i18n.pack_snapshot``), which already renders the language offline; a community pack is handed to
``hermes_cli.community_locales`` for a data-only install, so its code never runs. Nothing here accepts
a plugin name or URL. Everything is scoped to the active profile home: the install record,
``plugins.enabled`` and the plugin manager that must end up holding the pack's locale registration.

``upgrade_saved_language()`` is the one automatic caller: a CLI/TUI start in a profile whose saved
language (``HERMES_LANGUAGE``, else ``display.language``) is one no complete local layer renders (source
tree, staged snapshot, a pack THIS home loaded, its community data; a partial user overlay does not
count) gets that language's **official** pack at its in-tree pin, once. With ``background=True`` (the
CLI/TUI start) only the local decision runs before the prompt; the download runs in a detached child
(``python -m hermes_cli.language_packs``) whose outcome becomes the home's next startup notice, so a slow
clone, the install scan or a busy installer never holds the first prompt. It reads only the profile's
own files (never a browser's stored pick), and never installs a community pack (that profile is told the explicit command),
never lifts ``plugins.disabled``, never reinstalls a pack the user removed after an automatic install,
fetches nothing while ``security.allow_lazy_installs`` is off, and after a failure waits out the shared
left-core backoff (an hour, doubling to a week) so an offline machine pays the round trip once.
"""

from __future__ import annotations

import enum
import logging
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from agent.i18n import DEFAULT_LANGUAGE
from agent.i18n_layers import normalize_language_id, registered_packs

__all__ = ["LanguagePackError", "UpgradeOutcome", "ensure_language_pack", "language_pack_entry",
           "main", "upgrade_saved_language"]

logger = logging.getLogger(__name__)

#: Cross-process wait for another installer of the same pack in the same home.
_LOCK_WAIT_SECONDS = 600.0
#: A start waits at most this long for another unattended installer (the default-plugin child) to finish.
_STARTUP_INSTALLER_WAIT = 30.0
#: Homes this process already ran :func:`upgrade_saved_language` for.
_upgrade_attempted: set[str] = set()
_upgrade_guard = threading.Lock()
_locks: dict[str, tuple[threading.Lock, threading.local]] = {}
_lock_holders_guard = threading.Lock()


class LanguagePackError(RuntimeError):
    """The language pack could not be installed, enabled or loaded; nothing about the switch happened."""


def language_pack_entry(lang: str) -> Optional[Any]:
    """Install exactly the provider the offline picker advertised."""
    from agent.i18n import offered_language_packs
    from hermes_cli.plugin_catalog import get_catalog_entry

    offer = offered_language_packs().get(lang)
    if offer is None:
        return None
    entry = get_catalog_entry(offer.entry)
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
    if entry is not None and entry.tier == "official":
        from agent.i18n import snapshot_serves
        if snapshot_serves(lang_id, entry.name):
            # The build staged this pack's data: the language renders now, so nothing downloads. A
            # profile install of the pack, when enabled, still loads above it through discovery.
            return
    if entry is None:
        from agent.i18n import supported_languages
        if lang_id in supported_languages():
            return
        raise LanguagePackError(f"No language pack for '{lang_id}' is available in the plugin catalog.")
    with _install_lock(entry.name):
        if entry.tier == "community":
            # Data-only path: the community pack's locale files, never its plugin code.
            from hermes_cli.community_locales import install_locale_data, locale_data_current
            from hermes_cli.plugins_cmd_catalog import raise_if_removed
            raise_if_removed(entry.name, entry.repo)
            if not locale_data_current(entry, lang_id):
                install_locale_data(entry, lang_id)
            return
        _ensure_entry(entry, lang_id)


@contextmanager
def _install_lock(entry_name: str, wait: float = _LOCK_WAIT_SECONDS) -> Iterator[None]:
    """One installer per (profile home, pack), across threads and processes: one pack serves many
    languages, and a second clone of it would fail on the first one's update lock. The file lock is
    per process (POSIX), so threads here also queue on an in-process lock."""
    from hermes_cli.auth import _file_lock
    from hermes_constants import get_hermes_home

    lock = get_hermes_home() / "cache" / "language-pack-locks" / f"{entry_name}.lock"
    with _lock_holders_guard:
        thread_lock, holder = _locks.setdefault(str(lock), (threading.Lock(), threading.local()))
    message = f"language pack '{entry_name}' install busy"
    if not thread_lock.acquire(timeout=wait):
        raise TimeoutError(message)
    try:
        with _file_lock(lock, holder, wait, message):
            yield
    finally:
        thread_lock.release()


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
    result = _install_pinned(entry)
    if not result.get("ok"):
        raise LanguagePackError(
            f"Could not install the '{entry.name}' language pack: {result.get('error') or 'unknown error'}")
    if not result.get("enabled"):
        raise LanguagePackError(
            f"The '{entry.name}' language pack is installed but disabled in this profile "
            f"(`hermes plugins enable {result.get('plugin_name') or entry.name}`).")
    return str(result["plugin_name"])


def _install_pinned(entry: Any, *, unattended: bool = False) -> dict[str, Any]:
    """The catalog install of *entry* at its in-tree pin (kill list, scan, enable + load). *unattended* (the
    startup upgrade) never lifts a ``plugins.disabled`` entry, one written while the download ran included."""
    from hermes_cli.plugins_cmd_install import dashboard_install_plugin
    return dashboard_install_plugin("", catalog_name=entry.name, force=False, enable=True, pinned_entry=True,
                                    inspected_sha=entry.sha, assume_deps_consent=False, unattended=unattended)


def _activate(name: str) -> None:
    from hermes_cli.plugins_activation import activate_plugin_now
    activate_plugin_now(name)


def _pack_loaded(name: str, lang_id: str) -> bool:
    """True when THIS profile's plugin manager loaded *name* without error and the i18n registry holds
    a layer for *lang_id* that this home registered."""
    from hermes_cli.plugins import get_plugin_manager

    loaded = next((p for p in get_plugin_manager().list_plugins() if p["name"] == name), None)
    if loaded is None or not loaded["enabled"] or loaded["error"]:
        return False
    source = f"plugin:{name}"
    return any(pack.lang == lang_id and pack.source == source and pack.messages for pack in registered_packs())


# ── Startup upgrade of a saved language ──


class UpgradeOutcome(enum.Enum):
    """What :func:`upgrade_saved_language` did for the active home."""
    SKIPPED = "skipped"              # tried already in this process, config ignored, or a frozen worker
    NOT_NEEDED = "not_needed"        # English/auto, a local layer supplies it, or no catalog pack offers it
    ALREADY = "already"              # the home has the pack installed (enabled: discovery loads it)
    INSTALLED = "installed"
    COMMUNITY = "community"          # only a community pack offers it: told the explicit command, nothing fetched
    KEPT_DISABLED = "kept_disabled"  # plugins.disabled names the pack: never lifted
    REMOVED = "removed"              # the one automatic install is spent and the user removed the pack
    LAZY_OFF = "lazy_off"            # security.allow_lazy_installs is off: nothing fetched
    BACKED_OFF = "backed_off"        # an earlier attempt failed recently: nothing fetched
    BUSY = "busy"                    # another installer holds this home's pack lock, or the machine lock past the wait
    STARTED = "started"              # background=True: a detached child runs the download (outcome: a kept notice)
    FAILED = "failed"


def upgrade_saved_language(*, say: Optional[Callable[[str], None]] = None,
                           background: bool = False) -> UpgradeOutcome:
    """CLI/TUI start hook: give the active home the official pack its saved language needs, once.

    One attempt per process and home. A home whose pack is already recorded as present costs one JSON read
    and one install-record read (no catalog scan). Outcomes go to *say* (default stderr). *background*
    returns :attr:`UpgradeOutcome.STARTED` once only the download is left and hands it to a detached
    child of this installation (:func:`_spawn_restore`): the clone, the scan (CPU-bound, it would starve
    the prompt's thread of the GIL) and any runtime preparation output stay out of this process and its
    terminal, and quitting the chat never cuts an install. The child reports through the home's next
    startup notice. Never raises."""
    return _attempt(say or (lambda message: print(message, file=sys.stderr)), background=background)


def _attempt(say: Callable[[str], None], *, background: bool, in_child: bool = False) -> UpgradeOutcome:
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli.config_backend import user_config_ignored
    from hermes_constants import get_hermes_home, hermes_home_key

    if user_config_ignored() or worker_config_snapshot() is not None:
        return UpgradeOutcome.SKIPPED
    home = Path(get_hermes_home())
    with _upgrade_guard:
        key = hermes_home_key(home)
        if key in _upgrade_attempted:
            return UpgradeOutcome.SKIPPED
        _upgrade_attempted.add(key)
    try:
        plan = _upgrade(home, say)
        if not isinstance(plan, _Download):
            return plan
        if not background:
            return plan.run(say, in_child=in_child)
        _spawn_restore(home)
        say(f"Installing the official '{plan.entry.name}' language pack for your saved display language "
            f"'{plan.lang}' in the background; Hermes shows English until it is ready.")
        return UpgradeOutcome.STARTED
    # ConfigBackendUnavailable is a SystemExit; neither may stop a start.
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- a language upgrade never stops a start
        logger.warning("language pack upgrade failed for %s: %s", home, exc, exc_info=True)
        return UpgradeOutcome.FAILED


def _spawn_restore(home: Path) -> None:
    """Start this module as a detached child in *home* (:func:`main` there runs the download)."""
    import os
    import subprocess

    from hermes_cli._launchers import runtime_command
    from hermes_cli._subprocess_compat import popen_detached, reap_in_background
    from pm.paths import install_root
    env = {**os.environ, "HERMES_HOME": str(home)}
    # The interpreter running this chat: a checkout on a developer venv has no store environment to select.
    argv = runtime_command(install_root(), (), module="hermes_cli.language_packs", home=home, python=sys.executable)
    # detached-spawn: ok — a pinned pack install must neither hold the first prompt nor die when the chat quits; one installer per home (OS lock)
    proc = popen_detached(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, close_fds=True)
    reap_in_background(proc)


def main() -> int:
    """The detached restore child: the same upgrade, run to the end, reported as the home's next startup
    notice (this child has no terminal)."""
    from hermes_constants import get_hermes_home
    home = Path(get_hermes_home())
    outcome = _attempt(_kept_notice(home), background=False, in_child=True)
    logger.info("background language pack upgrade for %s: %s", home, outcome.value)
    return 0 if outcome is not UpgradeOutcome.FAILED else 1


def _kept_notice(home: Path) -> Callable[[str], None]:
    def keep(message: str) -> None:
        from hermes_cli.left_core_migration import defer_startup_notice
        defer_startup_notice(message, log=False, home=home)
        logger.info("language pack upgrade: %s", message)
    return keep


def _saved_language() -> str:
    """The active home's saved language as ``agent.i18n.get_language`` ranks it: the profile's
    ``HERMES_LANGUAGE``, else ``display.language``. Only profile files: never a client's stored pick."""
    from agent.secret_scope import get_secret
    from hermes_cli.config import load_config_readonly
    # An unbound multiplexed request must fail closed, not install for the launch profile.
    env_lang = get_secret("HERMES_LANGUAGE")
    if env_lang and str(env_lang).strip():
        return str(env_lang).strip()
    return str((load_config_readonly().get("display") or {}).get("language") or "").strip()


def _upgrade(home: Path, say: Callable[[str], None]) -> UpgradeOutcome | _Download:
    raw = _saved_language()
    saved = normalize_language_id(raw)
    if not saved or saved.split("-", 1)[0] == DEFAULT_LANGUAGE:
        return UpgradeOutcome.NOT_NEEDED
    state = _UpgradeState(home)
    served = state.served(saved)
    if served and _installed_dir(served) is not None and _is_enabled(served) and not _listed_disabled(home, served):
        return UpgradeOutcome.ALREADY  # recorded before: no catalog scan on every start
    from agent.i18n import complete_language_id, resolve_language_id
    if complete_language_id(raw, str(home)) not in (None, DEFAULT_LANGUAGE):
        # A whole catalog already renders it (staged snapshot, this home's loaded pack or community data),
        # base fallback included (a saved pt-br renders the snapshot's pt): never download for it. A user
        # overlay alone does not count: it is partial, and the pack goes underneath it.
        return UpgradeOutcome.NOT_NEEDED
    lang = resolve_language_id(raw, str(home))
    if not lang or lang == DEFAULT_LANGUAGE:
        return UpgradeOutcome.NOT_NEEDED
    # Before regional community packs were offered, pt-BR profiles used official pt.
    # Keep that fallback without rewriting the preference or downloading community code.
    if lang == "pt-br":
        lang = "pt"
    entry = language_pack_entry(lang)
    if entry is None:
        return UpgradeOutcome.NOT_NEEDED  # no catalog pack offers it
    if entry.tier != "official":
        state.say_once(lang, UpgradeOutcome.COMMUNITY, say, (
            f"⚠ Your saved display language '{lang}' is no longer built into Hermes, and only the community "
            f"'{entry.name}' pack provides it. Hermes never installs community packs automatically, so it shows "
            f"English: run `hermes config set display.language {lang}` to install it."))
        return UpgradeOutcome.COMMUNITY
    return _upgrade_official(home, entry, lang, saved, state, say)


def _upgrade_official(home: Path, entry: Any, lang: str, saved: str, state: _UpgradeState,
                      say: Callable[[str], None]) -> UpgradeOutcome | _Download:
    """Local checks first (disabled, present, removed, policy, backoff); a download owed is returned as a
    :class:`_Download` for the caller to run now or in the background child."""
    from hermes_cli.memory_provider_migration import _failed_recently
    from pm.install import lazy_installs_allowed

    settled = _settled_locally(home, entry, lang, saved, state, say)
    if settled is not None:
        return settled
    if not lazy_installs_allowed():
        state.say_once(lang, UpgradeOutcome.LAZY_OFF, say, (
            f"⚠ Your saved display language '{lang}' now comes from the official '{entry.name}' pack, which "
            f"this profile does not have. security.allow_lazy_installs is off, so Hermes did not fetch it and "
            f"shows English: run `hermes config set display.language {lang}` to install it."))
        return UpgradeOutcome.LAZY_OFF
    if _failed_recently(home, entry.name):
        logger.info("language pack %s failed recently for %s; retrying later", entry.name, home)
        return UpgradeOutcome.BACKED_OFF
    return _Download(home, entry, lang, saved, state)


class _Download:
    """The network half of the upgrade: everything local already decided an install is owed."""

    def __init__(self, home: Path, entry: Any, lang: str, saved: str, state: _UpgradeState) -> None:
        self.home, self.entry, self.lang, self.saved, self.state = home, entry, lang, saved, state

    def run(self, say: Callable[[str], None], *, in_child: bool = False) -> UpgradeOutcome:
        """*in_child*: the background child installs it; the chat already said so, and that chat (started
        before the pack existed) keeps English until the next start.

        This home's pack lock is tried first, without waiting: its holder is installing this very pack
        here (the restore child of a chat that just started, a gateway start, an explicit switch) and
        reports the outcome itself, so this caller says nothing rather than a misleading "busy"."""
        from contextlib import ExitStack

        from hermes_cli.default_plugins import installer_lock
        entry = self.entry
        with ExitStack() as held:
            try:
                held.enter_context(_install_lock(entry.name, wait=0))
            except TimeoutError:
                logger.info("language pack %s is being installed in %s by another process", entry.name, self.home)
                return UpgradeOutcome.BUSY
            if not in_child:
                say(f"Installing the official '{entry.name}' language pack for your saved display language "
                    f"'{self.lang}'…")
            try:
                held.enter_context(installer_lock(_STARTUP_INSTALLER_WAIT))
            except TimeoutError:  # nothing was tried: no failure stamp
                say(f"⚠ Another Hermes process is installing plugins, so the '{entry.name}' language pack was not "
                    f"installed now; Hermes shows English and retries at the next start.")
                return UpgradeOutcome.BUSY
            # Another process may have settled it meanwhile.
            settled = _settled_locally(self.home, entry, self.lang, self.saved, self.state, say)
            if settled is not None:
                return settled
            return _install_unattended(self.home, entry, self.lang, self.saved, self.state, say,
                                       restart_hint=in_child)


def _settled_locally(home: Path, entry: Any, lang: str, saved: str, state: _UpgradeState,
                     say: Callable[[str], None]) -> Optional[UpgradeOutcome]:
    """The outcome this home's own files already decide, or ``None`` when an install is owed."""
    installed = _installed_name(entry)
    if _listed_disabled(home, entry, installed):
        state.say_once(lang, UpgradeOutcome.KEPT_DISABLED, say, (
            f"⚠ Your saved display language '{lang}' comes from the '{entry.name}' language pack, but "
            f"plugins.disabled lists it, so Hermes shows English: run "
            f"`hermes plugins enable {installed or entry.name}` to turn it on."))
        return UpgradeOutcome.KEPT_DISABLED
    if installed and _is_enabled(installed):
        state.record(saved, entry.name)
        return UpgradeOutcome.ALREADY
    if installed is None and state.auto_installed(entry.name):
        state.say_once(lang, UpgradeOutcome.REMOVED, say, (
            f"⚠ Your saved display language '{lang}' comes from the '{entry.name}' language pack, which was "
            f"removed from this profile, so Hermes shows English: run "
            f"`hermes config set display.language {lang}` to install it again."))
        return UpgradeOutcome.REMOVED
    return None


def _install_unattended(home: Path, entry: Any, lang: str, saved: str, state: _UpgradeState,
                        say: Callable[[str], None], *, restart_hint: bool = False) -> UpgradeOutcome:
    from hermes_cli.memory_provider_migration import _note_failure, _note_success
    from hermes_cli.observability.shared_metrics.install_origin import install_origin
    try:
        with install_origin("migration"):
            result = _install_pinned(entry, unattended=True)
    except Exception as exc:  # health: allow BLE001 -- network, git, kill list: reported, never raised
        result = {"ok": False, "error": str(exc)}
    if not result.get("ok"):
        _note_failure(home, entry.name)  # the shared backoff: an hour, doubling to a week
        error = str(result.get("error") or "unknown error").strip().splitlines()[0].rstrip(". ")
        say(f"⚠ Could not install the official '{entry.name}' language pack for your saved display language "
            f"'{lang}': {error}. Hermes shows English and retries later; "
            f"`hermes config set display.language {lang}` installs it now.")
        return UpgradeOutcome.FAILED
    _note_success(home, entry.name)
    state.record(saved, entry.name, auto=True)
    if result.get("kept_disabled"):
        return _settled_locally(home, entry, lang, saved, state, say) or UpgradeOutcome.KEPT_DISABLED
    name = str(result.get("plugin_name") or entry.name)
    from agent.i18n import reset_language_cache
    reset_language_cache()
    if _pack_loaded(name, lang):
        say(f"✓ Installed the official '{entry.name}' language pack for your saved display language '{lang}'"
            + ("; restart Hermes to show it everywhere." if restart_hint else "."))
    else:
        say(f"⚠ Installed the '{entry.name}' language pack, but it did not register '{lang}'; "
            "run `hermes plugins list` to see its load error.")
    return UpgradeOutcome.INSTALLED


def _installed_dir(entry_name: str) -> Optional[Path]:
    from hermes_cli import plugins_cmd
    return plugins_cmd._catalog_installed_dir(entry_name)


def _listed_disabled(home: Path, entry: Any, installed: Optional[str] = None) -> bool:
    """``plugins.disabled`` names the pack (an entry or a catalog name) by its catalog name, its installed
    name or a legacy key."""
    from hermes_cli.plugin_identity import plugin_identity, plugin_listed
    from pm.plugins_state import read_home_selection
    plugins = (read_home_selection(home) or {}).get("plugins") or {}
    name = entry if isinstance(entry, str) else entry.name
    identity = plugin_identity(name) | (plugin_identity(installed) if installed else frozenset())
    return plugin_listed(identity, plugins.get("disabled") if isinstance(plugins, dict) else None)


class _UpgradeState:
    """``<home>/cache/language-pack-upgrade.json``: per home, the packs the startup upgrade installed
    (``auto``: its one automatic install, so a removal sticks), the pack each saved language resolved to
    (``served``: the next start skips the catalog scan) and the last one-time notice per language (``said``)."""

    def __init__(self, home: Path) -> None:
        from utils import read_json_or_empty
        self._path = home / "cache" / "language-pack-upgrade.json"
        self._data = read_json_or_empty(self._path)

    def served(self, saved: str) -> str:
        served = self._data.get("served")
        return str(served.get(saved) or "") if isinstance(served, dict) else ""

    def auto_installed(self, entry_name: str) -> bool:
        auto = self._data.get("auto")
        return isinstance(auto, list) and entry_name in auto

    def record(self, saved: str, entry_name: str, *, auto: bool = False) -> None:
        served = self._data.get("served")
        if not isinstance(served, dict):
            served = {}
        served[saved] = entry_name
        self._data["served"] = served
        if auto and not self.auto_installed(entry_name):
            previous = self._data.get("auto")
            self._data["auto"] = sorted({*(previous if isinstance(previous, list) else ()), entry_name})
        self._write()

    def say_once(self, lang: str, outcome: UpgradeOutcome, say: Callable[[str], None], message: str) -> None:
        said = self._data.get("said")
        if not isinstance(said, dict):
            said = {}
        if said.get(lang) == outcome.value:
            return
        say(message)
        said[lang] = outcome.value
        self._data["said"] = said
        self._write()

    def _write(self) -> None:
        from utils import atomic_json_write
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(self._path, self._data)
        except OSError as exc:
            logger.debug("language pack upgrade state not written for %s: %s", self._path, exc)


if __name__ == "__main__":
    sys.exit(main())
