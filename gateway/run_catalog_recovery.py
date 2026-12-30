"""What a gateway start does with the published plugin catalog: one download for every served home.

Before READY a home waits for that download only when it may have a plugin that is not bundled and its own copy
of the catalog is missing or due: the copy carries the recall list, and a recalled plugin must be refused
before it loads. The download starts beside the rest of the start (:func:`begin_catalog_download`), so it is
often done by then. All homes together wait at most :data:`_RECALL_WAIT_SECS`. A plugin that loaded before the
published recalls were here (on a slower link, or in the launch home, whose plugins load with its config) is
checked against them after READY, and unloaded if recalled (:func:`_unload_recalled`). Every other home is checked against the catalog already on disk and is owed one look at
the published one after READY (:func:`start_owed_catalog_look`), which may list a platform plugin newer than
both; a platform that look installs is started live by the platform reconcile.

Each home reads through :func:`hermes_cli.plugin_catalog.fetch_live_catalog` as it always did. Only the
request is shared: one home's cached copy never stands in for another's download.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# After READY the first chats open and the dashboard mounts; parsing the catalog waits for that to pass.
_LOOK_DELAY_SECS = 15.0
# The download is megabytes: a slow link must not hold READY past a client's connect budget for it.
_RECALL_WAIT_SECS = 5.0


class _Start:
    """One gateway start's download, and the homes owed a look after READY."""

    def __init__(self) -> None:
        from hermes_cli.plugin_catalog import SharedCatalogDownload
        self.download = SharedCatalogDownload()
        self._lock = threading.Lock()
        self._owed: list[Path] | None = []
        self._downloading: threading.Thread | None = None
        self._wait_until = 0.0
        self.recheck: set[Path] = set()  # homes with a plugin that may have loaded before the recalls were current

    def downloaded(self) -> bool:
        """Blocking. Whether the download (begun here by the first caller) ended, well or not, within the one
        wait every home shares."""
        from agent.memory_provider import spawn_context_thread

        def _run() -> None:
            with suppress(Exception):  # the outcome is kept for whoever reads the document
                self.download.document()
        with self._lock:
            if self._downloading is None:
                self._downloading = spawn_context_thread(_run, name="gateway-catalog-download")
                self._downloading.start()
                self._wait_until = time.monotonic() + _RECALL_WAIT_SECS
        self._downloading.join(max(0.0, self._wait_until - time.monotonic()))
        return not self._downloading.is_alive()

    def owe(self, home: Path) -> bool:
        """False once READY: a recovery still running then finishes its own work, as a slow install does."""
        with self._lock:
            if self._owed is None:
                return False
            self._owed.append(home)
            return True

    def take(self) -> list[Path]:
        with self._lock:
            owed, self._owed = self._owed or [], None
            return owed


_start: _Start | None = None
_starting: ContextVar[_Start | None] = ContextVar("gateway_start_catalog", default=None)


@contextmanager
def start_recovery(starting: bool = True) -> Iterator[None]:
    """Plugin recovery inside belongs to a gateway start (*starting*), not to a running gateway."""
    global _start
    if not starting:
        yield
        return
    from hermes_cli.plugin_catalog import share_catalog_download
    if _start is None:
        _start = _Start()
    token = _starting.set(_start)
    try:
        with share_catalog_download(_start.download):
            yield
    finally:
        _starting.reset(token)


def _may_have_plugins(home: Path) -> bool:
    """Whether anything but a bundled plugin could load in *home*, or serve it a dashboard page (a profile's
    dashboard lists the root's plugins too). Deliberately no guess at what the loaders
    would pick up, or at what is turned off: a wrong guess runs a recalled plugin, a needless yes waits once
    for a download every home shares."""
    from hermes_cli.plugins import _env_enabled
    from hermes_cli.plugins_discovery import discover_entrypoint_manifests
    from hermes_constants import get_default_hermes_root
    roots = [home / "plugins", get_default_hermes_root() / "plugins"]
    if _env_enabled("HERMES_ENABLE_PROJECT_PLUGINS"):
        roots.append(Path.cwd() / ".hermes" / "plugins")
    found = (child for root in roots if root.is_dir() for child in root.iterdir())
    return any(child.name != "__pycache__" and not (child.name.startswith(".") and child.is_file())
               for child in found) or bool(discover_entrypoint_manifests())


def _refresh_recalls(home: Path, start: _Start) -> None:
    """Bring the bound *home*'s recall list up to date before its plugins load. A copy still valid is kept;
    a missing or due one waits for the start's download, and past that wait the saved recalls stand. Whether
    its plugins loaded first is not known here: :func:`_unload_recalled` looks. A home that may not fetch, or has only bundled plugins, waits for nothing."""
    from hermes_cli.default_plugins import fetch_allowed
    from hermes_cli.plugin_catalog import fetch_live_catalog, live_cache_signature, live_fetch_recently_failed
    try:
        installed = _may_have_plugins(home)
    except Exception:  # health: allow BLE001 -- unsure means wait
        logger.debug("could not list the installed plugins of %s", home, exc_info=True)
        installed = True
    if not installed or not fetch_allowed(home):
        return
    start.recheck.add(home)
    if live_cache_signature() is None and not live_fetch_recently_failed() and not start.downloaded():
        return
    fetch_live_catalog()


def refresh_recalls_before_load(home: Path) -> None:
    """For work beside a gateway start that loads the bound *home*'s plugins, perhaps ahead of the home's own
    recovery: the same wait. None once they are loaded (a recall changes nothing then), or after READY."""
    from hermes_cli.plugin_catalog import share_catalog_download
    from hermes_cli.plugins import get_plugin_manager
    start = _start
    if start is None or get_plugin_manager()._discovered:
        return
    with share_catalog_download(start.download):
        _refresh_recalls(home, start)


def begin_catalog_download(profile_homes: list, *, skip: bool = False) -> None:
    """Start the download now, beside the start, if a served home is going to wait for it. Never blocks.
    *profile_homes*: ``(name, home)`` pairs, none for a start that serves only its own home. *skip*: a
    ``--sessions-only`` start recovers no plugin, so it asks for no catalog."""
    if skip:
        return
    from agent.memory_provider import spawn_context_thread
    from gateway.run import _profile_runtime_scope
    from hermes_constants import get_process_hermes_home
    homes = [Path(home) for _name, home in profile_homes] or [get_process_hermes_home()]

    def _run() -> None:
        start = _starting.get()
        assert start is not None  # spawned inside start_recovery()
        for home in homes:
            try:
                with _profile_runtime_scope(home, hydrate_secrets=False):
                    _refresh_recalls(home, start)
            except Exception:  # health: allow BLE001 -- the home's own recovery asks again
                logger.debug("early plugin catalog refresh failed for %s", home, exc_info=True)

    with start_recovery():
        spawn_context_thread(_run, name="gateway-start-catalog").start()


def recover_in(home: Path, *, report: Callable[[str], None]) -> list[str]:
    """:func:`hermes_cli.catalog_platforms.recover_in` for the bound *home*, except that a gateway start only
    makes an install the catalog on disk says is due, and leaves the rest to the look after READY."""
    from hermes_cli import catalog_platforms
    start = _starting.get()
    if start is not None:
        _refresh_recalls(home, start)
        if not catalog_platforms.install_due_on_disk(home) and start.owe(home):
            return []
    return catalog_platforms.recover_in(home, report=report)


def recover_secondary(home: Path, *, starting: bool) -> list[str]:
    """Blocking. A named profile's plugin recovery, before its plugins are discovered."""
    from gateway.run_startup import recover_left_core_in
    with start_recovery(starting):
        return recover_left_core_in(home, hydrate_secrets=False)


def _runs_recalled(plugin: Any) -> bool:
    """Whether *plugin* runs in the bound home although the catalog recalls it. One refused at load does not."""
    from hermes_cli.plugins_cmd_catalog import installed_plugin_removal
    manifest = plugin.manifest
    if manifest.source == "bundled" or not plugin.enabled or plugin.error:
        return False
    if installed_plugin_removal(manifest.name, manifest.path) is None:
        return False
    if manifest.kind != "model-provider":
        return True
    from providers import plugin_load_error  # providers/ loads (and refuses) these, not the plugin manager
    return not plugin_load_error(Path(manifest.path or manifest.name).name)


def _unload_recalled(runner: Any, loop: asyncio.AbstractEventLoop, start: _Start) -> None:
    """Blocking. For each home that may have loaded a plugin before the published recalls were here: when one it
    runs is recalled, reload that home's plugins, which unloads them all and refuses the recalled one as any
    start does."""
    from gateway.run import _profile_runtime_scope
    from gateway.run_plugin_rewire import reload_plugins_verb
    from hermes_cli.plugin_catalog import fetch_live_catalog, live_cache_signature, share_catalog_download
    from hermes_cli.plugins import get_plugin_manager
    for home in sorted(start.recheck):
        try:
            with share_catalog_download(start.download), _profile_runtime_scope(home, hydrate_secrets=False):
                if live_cache_signature() is None:
                    fetch_live_catalog()
                recalled = [plugin.manifest.name for plugin in list(get_plugin_manager()._plugins.values())
                            if _runs_recalled(plugin)]
            if recalled:
                logger.warning("Unloading plugin(s) the catalog recalled in %s: %s", home, ", ".join(recalled))
                reload_plugins_verb(runner, loop)({"home": str(home)})
        except Exception:  # health: allow BLE001 -- one home's failure never costs the others theirs
            logger.warning("could not apply the plugin recall list to %s", home, exc_info=True)


def _look(start: _Start, owed: list[Path]) -> list[Path]:
    """Blocking. The full recovery for each owed home the published catalog has something for. Returns the
    homes that got a plugin."""
    from gateway.run import _profile_runtime_scope
    from gateway.run_startup import recover_left_core_in
    from hermes_cli import plugin_catalog
    from hermes_cli.catalog_platforms import pending_entries
    from hermes_cli.default_plugins import fetch_allowed
    from hermes_constants import get_default_hermes_root, get_process_hermes_home, hermes_home_key
    launch, root = hermes_home_key(get_process_hermes_home()), hermes_home_key(get_default_hermes_root())
    entries: list = []
    parsed = None
    installed = []
    with plugin_catalog.share_catalog_download(start.download):
        for home in owed:
            # A named launcher's default root: the one home whose secret sources the boot may not have pulled.
            hydrate = hermes_home_key(home) == root != launch
            try:
                with _profile_runtime_scope(home, hydrate_secrets=hydrate):
                    if fetch_allowed(home):
                        plugin_catalog.fetch_live_catalog()
                        copy = plugin_catalog.live_cache_signature()  # equal for homes given the same download
                        if copy is None or copy != parsed:
                            entries, parsed = plugin_catalog.load_catalog_live(), copy
                        if not pending_entries(home, _catalog=entries):
                            continue
                if recover_left_core_in(home, hydrate_secrets=hydrate):
                    installed.append(home)
            except Exception:  # health: allow BLE001 -- one home's look never costs the others theirs
                logger.warning("plugin catalog look failed for %s", home, exc_info=True)
    return installed


async def _look_after_ready(runner: Any, start: _Start, owed: list[Path]) -> None:
    from agent.memory_provider import spawn_context_thread
    from gateway.run_platform_reconcile import requested_profile
    await asyncio.sleep(_LOOK_DELAY_SECS)
    if not runner._running:  # stopping: the next start looks
        return
    loop = asyncio.get_running_loop()

    def _start_platforms(homes: list[Path]) -> None:
        for home in homes:
            name, refused = requested_profile(runner, {"home": str(home)})
            if refused is None:  # a profile removed since boot is owed nothing
                runner._schedule_platform_reconcile(name, "plugin-installed")

    def _run() -> None:
        _unload_recalled(runner, loop, start)
        installed = _look(start, owed)
        if installed and not loop.is_closed():
            loop.call_soon_threadsafe(_start_platforms, installed)

    # A daemon thread, not the loop's executor: a slow download must not hold a gateway stop.
    spawn_context_thread(_run, name="gateway-catalog-look").start()


def start_owed_catalog_look(runner: Any) -> None:
    """Once READY: schedule the look (none when no home is owed one or has plugins to recheck, as with ``--sessions-only``)."""
    global _start
    start, _start = _start, None
    if start is not None and ((owed := start.take()) or start.recheck):
        runner._gateway_catalog_look = asyncio.get_running_loop().create_task(
            _look_after_ready(runner, start, owed), name="gateway-catalog-look")
