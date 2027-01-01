"""Code revision of a plugin as it sits on disk: what tells an updated plugin from an untouched one.

A forced re-discovery re-imports every plugin, so a module's identity or a load counter changes on
every sweep and says nothing about whether the code changed. The digest here is of the plugin's
source content (its ``.py`` files and manifests), so it is equal across sweeps of an untouched
plugin and differs once an update (a catalog re-pin, a git pull, files replaced in place) lands.

Two readers: the gateway's platform reconcile (an updated platform plugin's adapter is rebuilt from
the new code, an untouched one keeps running) and the dashboard's plugin API remount.
"""

from __future__ import annotations

import hashlib
import os
import stat
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_manifest import PluginManifest

# Never source: bytecode and vendored front-end packages.
_SKIP_DIRS = frozenset({"__pycache__", "node_modules"})
_MANIFESTS = frozenset({"plugin.yaml", "plugin.yml", "manifest.json", "pyproject.toml"})
_MAX_ATTESTED_BYTES = 64 * 1024 * 1024


def source_digest(root: Any) -> str:
    """Digest of the Python sources and manifests under directory ``root`` (path + content, so a
    checkout that rewrites files with the same bytes reads as unchanged). The digest of nothing for a
    path that is not a readable directory. Blocking: reads the files.

    Only the directory's own regular files are read. ``root`` itself may be a link (a plugin installed
    as a link to a checkout); a link inside it is never followed, to a file or a directory: what it
    names lives outside the plugin, so its content is not this plugin's code. The link's target path
    counts instead, so a re-pointed link still reads as a change."""
    digest = hashlib.sha256()
    try:
        base = Path(str(root)).resolve()
    except (OSError, RuntimeError):
        return digest.hexdigest()[:16]
    for dirpath, dirnames, filenames in os.walk(base):  # followlinks=False: linked directories are not entered
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        links = [name for name in dirnames if Path(dirpath, name).is_symlink()]
        sources = sorted(name for name in filenames if name.endswith(".py") or name in _MANIFESTS)
        for filename in (*links, *sources):
            path = Path(dirpath, filename)
            try:
                status = path.lstat()
                if stat.S_ISLNK(status.st_mode):
                    body = b"link:" + os.fsencode(os.readlink(path))
                elif stat.S_ISREG(status.st_mode):
                    body = path.read_bytes()
                else:
                    continue
            except OSError:
                continue
            digest.update(path.relative_to(base).as_posix().encode("utf-8", "surrogatepass"))
            digest.update(b"\0" + hashlib.sha256(body).digest())
    return digest.hexdigest()[:16]


class ReloadResult(Enum):
    ACTIVATED = "activated"
    REJECTED = "rejected"
    INELIGIBLE = "ineligible"  # needs ordinary discovery: the update is not a like-for-like tool replacement
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class ReloadFailure:
    """Only the active plugin owns its last failed receipt. Replacement drops this state."""

    version: tuple[int, str]
    delay: float
    retry_at: float
    ineligible: bool = False

    def blocks(self, version: tuple[int, str]) -> bool:
        return self.version == version and time.monotonic() < self.retry_at

    @classmethod
    def record(cls, version: tuple[int, str], previous: ReloadFailure | None,
               result: ReloadResult) -> ReloadFailure:
        # An incompatible contract or failed register() can have side effects. Only
        # an explicit request or a different publication may try that code again.
        if result is not ReloadResult.UNREADABLE:
            return cls(version, 0, float("inf"), ineligible=result is ReloadResult.INELIGIBLE)
        # A preflight error on a manual retry must not re-enable a rejected registration.
        if previous is not None and previous.version == version and not previous.delay:
            return previous
        prior = previous.delay if previous is not None and previous.version == version else 0
        delay = min(900, 2 * prior) if prior else 60
        return cls(version, delay, time.monotonic() + delay)


def scan_publication(
    manager: PluginManager, staged: dict[str, tuple[dict[str, bytes], bool] | None] | None = None,
) -> tuple[dict, dict[str, PluginManifest]]:
    """Stage the winning manifests without changing the live manager."""
    from hermes_cli.plugins_discovery import _get_disabled_plugins, _get_enabled_plugins
    from pm.environments import published_plugin_records

    try:
        index = published_plugin_records(manager.owner_home)
        winners = manager._winning_manifests()
        if index != published_plugin_records(manager.owner_home):
            raise BlockingIOError("Plugin publication changed during discovery")
    except BlockingIOError:
        if manager._sweep_finished:
            raise  # the previous sweep stays in force
        # Nothing is loaded yet. Starting without plugins would also start without the ones that guard tool
        # calls, so load what is on disk, unmanaged: it only loses hot replacement.
        return {}, manager._winning_manifests()
    if staged is not None and index:
        # Unload callbacks can span a second publication. Pin eligible Python packages
        # before teardown so both their entry points and lazy imports match this scan.
        manager._stage_managed_sources(staged, winners, index, _get_disabled_plugins(), _get_enabled_plugins())
        if index != published_plugin_records(manager.owner_home):
            raise BlockingIOError("Plugin publication changed while staging sources")
    return index, winners


def publication_versions(home: Path) -> dict[str, tuple[int, str]]:
    """One committed installation index per poll. Never treat a writable tree as immutable."""
    from pm.environments import published_plugin_records

    records = published_plugin_records(home)
    return {key: version for key, record in records.items() if (version := publication_id(record))}


def publication_id(record: Any) -> tuple[int, str] | None:
    if isinstance(record, dict):
        generation, digest = record.get("generation"), record.get("published_digest")
        if (type(generation) is int and generation > 0 and isinstance(digest, str)
                and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)):
            return generation, digest
    return None


def installed_sources(root: Path, version: tuple[int, str]) -> tuple[dict[str, bytes], bool] | None:
    """The package's code as it is on disk now, and whether the tree is still the published one.

    Plugins write data into their own directory and users edit installed code; backups and profile clones drop
    caches. All of those load as they are, they only lose hot replacement. None: links, native extensions or
    unreadable files need the ordinary filesystem importer."""
    from pm.store import tree_digest

    sources: dict[str, bytes] = {}
    try:
        reload_revision(root, sources=sources)
        attested = _cheap_to_hash(root) and tree_digest(root) == version[1]
    except OSError:
        return None
    return (sources, attested) if "__init__.py" in sources else None


def _cheap_to_hash(root: Path) -> bool:
    """Every start hashes the tree, so gigabytes of plugin data (or a pipe, which never ends) only cost hot replacement."""
    total = 0
    for directory, _dirs, files in os.walk(root):
        for name in files:
            info = os.lstat(os.path.join(directory, name))
            total += info.st_size
            if total > _MAX_ATTESTED_BYTES or not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
                return False
    return True


class UnfreezablePluginLayout(OSError):
    """Plugin directory cannot be frozen into an in-memory revision (links, native extensions, non-regular files)."""


def reload_revision(plugin_dir: Path, *, sources: dict[str, bytes] | None = None,
                    skip_dirs: frozenset[str] = frozenset()) -> str:
    """Read a complete candidate once. Bind lazy Python imports to exactly the bytes hashed.

    scandir supplies file type information on Windows without a second stat per entry.
    Directory links and unreadable sources cannot form an isolated candidate.
    """
    digest = hashlib.sha256()
    pending = [(os.fspath(plugin_dir), "")]
    while pending:
        directory, prefix = pending.pop()
        subdirs = []
        with os.scandir(directory) as listing:
            entries = sorted(listing, key=lambda e: e.name)
        for entry in entries:
            name = entry.name
            if name in _SKIP_DIRS or name.startswith("."):
                continue
            relative = prefix + name
            if entry.is_symlink():
                raise UnfreezablePluginLayout(f"Cannot freeze linked plugin source: {entry.path}")
            if entry.is_dir(follow_symlinks=False):
                if name in skip_dirs:
                    continue
                if os.name == "nt" and getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0):
                    raise UnfreezablePluginLayout(f"Cannot freeze plugin junction: {entry.path}")
                subdirs.append((entry.path, relative + "/"))
                continue
            if sources is not None and name.endswith((".so", ".pyd")):
                raise UnfreezablePluginLayout(f"Native plugin code requires a fresh activation: {entry.path}")
            if not name.endswith(".py") and name not in _MANIFESTS:
                continue
            if not entry.is_file(follow_symlinks=False):
                raise UnfreezablePluginLayout(f"Not a regular plugin source: {entry.path}")
            with open(entry.path, "rb") as stream:
                body = stream.read()
            if sources is not None and name.endswith(".py"):
                sources[relative] = body
            digest.update(relative.encode("utf-8", "surrogatepass"))
            digest.update(b"\0" + hashlib.sha256(body).digest())
        pending.extend(reversed(subdirs))
    return digest.hexdigest()


RETAINED_RELEASE = "The new version failed to load, so the previous version is still running. The log has the reason"


def retained_release(manager: Any, key: str) -> bool:
    """Whether *key* still runs its previous version because the published one's code failed. A restart would
    load that code again without the previous version to fall back on, so it must not be advised."""
    try:
        version = publication_versions(manager.owner_home).get(key)
    except (OSError, ValueError):
        return False  # an install is in progress, so the recorded failure may be an older version's
    with manager._discovery_lock:
        current = manager._plugins.get(key)
        failure = getattr(current, "reload_failure", None)
        return bool(failure is not None and failure.version == version and current.enabled
                    and not failure.ineligible and not failure.delay)


def activate_published(manager: Any, key: str) -> bool | None:
    """True if activated, False if the running version must stay, None for ordinary discovery."""
    can_reload = getattr(manager, "can_reload_tools", None)
    if not key or can_reload is None:
        return None
    try:
        version = publication_versions(manager.owner_home).get(key)
        if version is None:
            return None
        with manager._discovery_lock:
            current = manager._plugins.get(key)
            # A receipt is attached before import. Failed loads still need discovery.
            if current is None or not current.enabled or current.error:
                return None
            # Nothing new was published, so this is a re-enable or a repeated request: the grants,
            # settings or files may have changed since register() last ran.
            if current.publication == version or not can_reload(key):
                # Platform, dashboard, provider, portable, hosted, and mixed plugins use
                # full discovery so platform reconciliation and dashboard API remount run.
                return None
        if key in manager.reload_changed_plugins({key}):
            return True
        with manager._discovery_lock:
            current = manager._plugins.get(key)
            failure = current.reload_failure if current is not None else None
            if failure is not None and failure.version == version and failure.ineligible:
                return None  # the running handlers keep their own modules, so a full discovery is safe
            return current is not None and current.enabled and not current.error and current.publication == version
    except (OSError, ValueError):
        return False


def reconcile_publications(manager: Any, *, audit: bool) -> None:
    """Recover missed update notifications without unloading unrelated plugins or running loose edits."""
    with manager._discovery_lock:
        active = {key: plugin for key, plugin in manager._plugins.items() if manager.can_reload_tools(key)}
    if not active:
        return
    versions = publication_versions(manager.owner_home)
    # A legacy module has no attested generation. Never label it with a later receipt.
    pending = {key for key, plugin in active.items()
               if key in versions and plugin.publication != versions[key]
               and (plugin.reload_failure is None or not plugin.reload_failure.blocks(versions[key]))}
    if pending:
        manager.reload_changed_plugins(pending, automatic=True)
    if audit:
        _audit_publications(manager.owner_home, active, versions)


def _audit_publications(home: Path, active: dict, versions: dict) -> None:
    """Report local drift without executing uncommitted edits or blocking other plugins."""
    import logging
    from pm.store import tree_digest

    logger = logging.getLogger("hermes_cli.plugins")
    for key, plugin in active.items():
        version = versions.get(key)
        if not version or plugin.publication != version or plugin.drift_reported:
            continue
        root = home / "plugins" / key
        try:
            if (root.is_symlink() or not root.is_dir()
                    or _cheap_to_hash(root) and tree_digest(root) != version[1]):
                logger.warning("Plugin %s differs from the published version; retaining its loaded code", key)
                plugin.drift_reported = True
        except OSError:
            logger.warning("Cannot verify plugin %s; retaining its loaded code", key, exc_info=True)
            plugin.drift_reported = True


def plugin_revision(loaded: Any) -> str:
    """``<manifest version>:<source digest>`` of one ``LoadedPlugin``, "" for None.

    Read once per load and kept on the entry (a re-discovery builds fresh entries), so it names the
    code that load imported: a later read of the same entry never reports files that changed on
    disk since and no reload has picked up yet. Blocking on its first read."""
    if loaded is None:
        return ""
    revision = getattr(loaded, "revision", None)
    if revision is None:
        manifest = getattr(loaded, "manifest", None)
        path = getattr(manifest, "path", None)
        revision = f"{getattr(manifest, 'version', '') or ''}:{source_digest(path) if path else ''}"
        try:
            loaded.revision = revision
        except AttributeError:  # an entry that cannot hold it is read again next time
            pass
    return revision
