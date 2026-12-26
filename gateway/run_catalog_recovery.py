"""What a gateway start does with the published plugin catalog: one download for every served home.

Before READY a home waits for that download only when it has a plugin that is not bundled and its own copy
of the catalog is missing or due: the copy carries the recall list, and a recalled plugin must be refused
before it loads. The download starts beside the rest of the start (:func:`begin_catalog_download`), so it is
often done by then. Every other home is checked against the catalog already on disk and is owed one look at
the published one after READY (:func:`start_owed_catalog_look`), which may list a platform plugin newer than
both; a platform that look installs is started live by the platform reconcile.

Each home reads through :func:`hermes_cli.plugin_catalog.fetch_live_catalog` as it always did. Only the
request is shared: one home's cached copy never stands in for another's download.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# After READY the first chats open and the dashboard mounts; parsing the catalog waits for that to pass.
_LOOK_DELAY_SECS = 15.0


class _Start:
    """One gateway start's download, and the homes owed a look after READY."""

    def __init__(self) -> None:
        from hermes_cli.plugin_catalog import SharedCatalogDownload
        self.download = SharedCatalogDownload()
        self._lock = threading.Lock()
        self._owed: list[Path] | None = []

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


def _undescribed_plugin(root: Path, described: set[str]) -> bool:
    """Whether *root* holds plugin code no manifest describes (a secret store or model provider may not)."""
    return any(child.name not in described and not child.name.startswith((".", "__")) and child.is_dir()
               and next(child.rglob("*.py"), None) is not None for child in root.iterdir())


def _has_installed_plugin(home: Path) -> bool:
    """Whether *home* has a plugin that is not bundled and not turned off. Not only the enabled ones: model
    providers and secret stores load without being listed. Reads manifests, loads nothing."""
    from hermes_cli.left_core_migration.homes import _plugins_listed
    from hermes_cli.plugin_identity import plugin_identity
    from hermes_cli.plugins import _env_enabled
    from hermes_cli.plugins_discovery import discover_entrypoint_manifests, manifest_key, scan_directory
    roots = [home / "plugins"]
    if _env_enabled("HERMES_ENABLE_PROJECT_PLUGINS"):
        roots.append(Path.cwd() / ".hermes" / "plugins")
    manifests = discover_entrypoint_manifests()
    for root in filter(Path.is_dir, roots):
        found = scan_directory(root, "user")
        described = {Path(manifest.path).relative_to(root).parts[0] for manifest in found if manifest.path}
        if _undescribed_plugin(root, described):
            return True
        manifests += found
    return any(not _plugins_listed(home, plugin_identity(manifest_key(manifest), manifest.name))[1]
               for manifest in manifests)


def _refresh_recalls(home: Path) -> None:
    """Bring the bound *home*'s recall list up to date before its plugins load. A copy still valid is kept;
    a missing or due one waits for the start's download. A home that may not fetch, or has no plugin a
    recall could name, waits for nothing."""
    from hermes_cli.default_plugins import fetch_allowed
    from hermes_cli.plugin_catalog import fetch_live_catalog
    try:
        installed = _has_installed_plugin(home)
    except Exception:  # health: allow BLE001 -- unsure means wait
        logger.debug("could not list the installed plugins of %s", home, exc_info=True)
        installed = True
    if installed and fetch_allowed(home):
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
        _refresh_recalls(home)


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
        for home in homes:
            try:
                with _profile_runtime_scope(home, hydrate_secrets=False):
                    _refresh_recalls(home)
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
        _refresh_recalls(home)
        if not catalog_platforms.install_due_on_disk(home) and start.owe(home):
            return []
    return catalog_platforms.recover_in(home, report=report)


def recover_secondary(home: Path, *, starting: bool) -> list[str]:
    """Blocking. A named profile's plugin recovery, before its plugins are discovered."""
    from gateway.run_startup import recover_left_core_in
    with start_recovery(starting):
        return recover_left_core_in(home, hydrate_secrets=False)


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
        installed = _look(start, owed)
        if installed and not loop.is_closed():
            loop.call_soon_threadsafe(_start_platforms, installed)

    # A daemon thread, not the loop's executor: a slow download must not hold a gateway stop.
    spawn_context_thread(_run, name="gateway-catalog-look").start()


def start_owed_catalog_look(runner: Any) -> None:
    """Once READY: schedule the look (none when no home is owed one, as with ``--sessions-only``)."""
    global _start
    start, _start = _start, None
    if start is not None and (owed := start.take()):
        runner._gateway_catalog_look = asyncio.get_running_loop().create_task(
            _look_after_ready(runner, start, owed), name="gateway-catalog-look")
