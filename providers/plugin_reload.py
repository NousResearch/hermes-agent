"""Load ``$HERMES_HOME`` provider plugins into a home layer, and swap in an updated one whole (#153300).

A provider plugin used to be imported once per process. An update then never reached a running gateway, and a
plugin importing part of its package on first use (inside ``create_client``) read that one file from the new
tree against siblings loaded from the old one.

Each tree is imported from its own frozen copy, under its own module name (the plugin's base name plus a
fingerprint of its files), into a staging layer, and only a complete import is published: the plugin's previous
registrations stay live until then, and stay live if the new tree fails to import. The previous package stays
in ``sys.modules`` with its ``__path__`` on its own copy, so anything built from it (a cached agent's client)
imports even its not-yet-loaded files from that version: every object runs one version end to end, never a mix.

The copies are read for the whole life of the process, so they live under ``<root>/runtime/provider-plugins`` (the
Hermes root, which deleting a profile never removes) and not in a temp dir that is cleaned by age (#156493). A
process that takes the setup lock makes an ``owned-`` root and holds an OS lock on its ``owner.lock`` until it exits;
the next such process reclaims the owned roots whose lock file nobody holds: their process is gone, killed or
crashed included. Creating a root and that sweep run under the setup lock, so a sweep never sees a root its owner has
made but not locked yet. A process that cannot take the setup lock makes an ``unswept-`` root instead, which no sweep
matches: removed on its normal exit, left behind by a crash.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import logging
import os
import shutil
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from hermes_cli.home_data_layout import PROVIDER_PLUGIN_SNAPSHOT_PARTS
from hermes_constants import get_default_hermes_root, mkdir_under_hermes_home
from pm.filesystem import long_root

logger = logging.getLogger(__name__)

# Directories inside a plugin tree that never hold code the provider imports.
_SKIP_DIRS = frozenset({"__pycache__", ".git", "node_modules", "tests", "evals", ".venv"})
_SNAPSHOT_IGNORE_ANY = shutil.ignore_patterns("__pycache__", ".git", "node_modules", ".venv")
_SNAPSHOT_SKIP_DIRS_ONLY = frozenset({"tests", "evals"})  # a regular file with one of these names is runtime data


def _snapshot_ignore(src: str, names: list[str]) -> set[str]:
    return _SNAPSHOT_IGNORE_ANY(src, names) | {
        n for n in names if n in _SNAPSHOT_SKIP_DIRS_ONLY and os.path.isdir(os.path.join(src, n))}
# The directory is Hermes-private, and these names are reserved in it. A sweep reclaims "owned-" roots (made under
# the setup lock) once their owner.lock exists and nobody holds it, and finishes "_REAPING_PREFIX" claims; entries
# under any other name are never touched.
_OWNED_PREFIX = "owned-"
_UNSWEPT_PREFIX = "unswept-"
_REAPING_PREFIX = f".reaping-{_OWNED_PREFIX}"
_OWNER_LOCK = "owner.lock"
_SETUP_LOCK = ".setup.lock"
_SETUP_WAIT_SECONDS = 30
# One directory per process for the frozen copies; removed on a normal exit, reclaimed later otherwise.
_snapshot_root: Path | None = None
_snapshot_lock = threading.Lock()


def _owner_gone(root: Path) -> bool:
    """Whether *root* has an owner lock file that nobody holds. A root without one is not provably ours (a directory
    someone made by hand, or an owner that died between creating its root and locking it) and is left alone."""
    from pm.filesystem import lock_fd, unlock_fd

    try:
        fd = os.open(root / _OWNER_LOCK, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        if lock_fd(fd, wait=False):
            unlock_fd(fd)
            return True
        return False
    finally:
        os.close(fd)


def _claim_dead_roots(parent: Path) -> list[Path]:
    """Rename the owned roots whose owner is gone, and the claims a sweeper killed mid-delete left behind, to fresh
    names; the caller deletes them after releasing the setup lock, so a large dead root never holds up other
    processes starting. A claim another sweeper is still deleting can be taken again and deleted twice: both deletes
    ignore errors, so the cost is the duplicated work."""
    claimed = []
    with contextlib.suppress(OSError):
        for entry in parent.iterdir():
            if entry.is_symlink() or not entry.is_dir():
                continue
            with contextlib.suppress(OSError):  # unreadable, or another user's: not ours to judge
                leftover = entry.name.startswith(_REAPING_PREFIX)
                if leftover or (entry.name.startswith(_OWNED_PREFIX) and _owner_gone(entry)):
                    claim = parent / f"{_REAPING_PREFIX}{uuid.uuid4().hex}"
                    os.rename(entry, claim)
                    claimed.append(claim)
    return claimed


def _release_root(root: Path, owner_fd: int | None, creator_pid: int) -> None:
    # A forked child inherits this hook and shares the flock (it belongs to the open file): its exit must
    # neither delete the parent's live copy nor drop the parent's lock.
    if os.getpid() != creator_pid:
        return
    if owner_fd is not None:
        with contextlib.suppress(OSError):
            os.close(owner_fd)
    shutil.rmtree(long_root(root), ignore_errors=True)


def _new_root() -> Path:
    """This process's root: ``owned-`` with its owner lock held until the process exits, or ``unswept-`` without one
    when the setup lock is unavailable."""
    from pm.filesystem import lock_path

    parent = mkdir_under_hermes_home(get_default_hermes_root().joinpath(*PROVIDER_PLUGIN_SNAPSHOT_PARTS))
    try:
        setup_fd = lock_path(parent / _SETUP_LOCK, timeout=_SETUP_WAIT_SECONDS)
    except PermissionError:  # another user's lock file: a home shared across UIDs
        setup_fd = None
    if setup_fd is None:
        # Without the setup lock a sweep could see this root before its owner lock is taken, so make it under a
        # name no sweep matches. It is still removed on a normal exit; after a crash it stays.
        logger.warning("Could not take %s; this process's provider plugin snapshots will not be reclaimed if it "
                       "crashes, and it reclaims no others", parent / _SETUP_LOCK)
        root = Path(tempfile.mkdtemp(prefix=_UNSWEPT_PREFIX, dir=parent))
        atexit.register(_release_root, root, None, os.getpid())
        return root
    claimed: list[Path] = []
    try:
        claimed = _claim_dead_roots(parent)
        root = Path(tempfile.mkdtemp(prefix=_OWNED_PREFIX, dir=parent))
        try:
            owner_fd = lock_path(root / _OWNER_LOCK, timeout=0)
        except BaseException:
            shutil.rmtree(long_root(root), ignore_errors=True)
            raise
        if owner_fd is None:
            shutil.rmtree(long_root(root), ignore_errors=True)
            raise OSError(f"{root / _OWNER_LOCK} is held by another process")
    finally:
        os.close(setup_fd)
        for claim in claimed:
            shutil.rmtree(long_root(claim), ignore_errors=True)
    atexit.register(_release_root, root, owner_fd, os.getpid())
    return root


def _snapshot(plugin_dir: Path, module_name: str) -> Path:
    """A frozen copy of *plugin_dir* for *module_name* (per home, plugin and tree), named like the original
    (load errors key on it). Copied into a private directory and published by one rename, so a concurrent scan
    never imports a half-written copy; a failed copy leaves nothing behind."""
    global _snapshot_root
    with _snapshot_lock:
        if _snapshot_root is None:
            _snapshot_root = _new_root()
    # A short digest of module_name avoids repeating the plugin name twice under Windows MAX_PATH, while
    # long_root() keeps copy, rename, and cleanup safe when files inside the plugin still exceed 260 chars.
    slot = hashlib.sha1(module_name.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    target = _snapshot_root / slot / plugin_dir.name
    # Return the long spelling too: CPython imports every module beneath the returned dir, and an ordinary
    # path past 260 chars fails to open there when LongPathsEnabled is 0.
    target_fs = long_root(target)
    if target_fs.is_dir():
        return target_fs
    target_fs.parent.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix=".copy-", dir=target_fs.parent))
    try:
        shutil.copytree(long_root(plugin_dir), private / plugin_dir.name, ignore=_snapshot_ignore)
        os.rename(private / plugin_dir.name, target_fs)
    except OSError:
        if not target_fs.is_dir():  # another scan publishing the same copy first is fine
            raise
    finally:
        shutil.rmtree(long_root(private), ignore_errors=True)
    return target_fs


def tree_fingerprint(plugin_dir: Path) -> str:
    """Digest of the plugin's Python files and manifest (path, size, mtime) and of the folder that holds it: it
    moves whenever an update rewrites them, however the plugin was installed. ``plugins/x`` and
    ``plugins/model-providers/x`` load under one name, so a copy or move that keeps the times is still another tree.
    The home in front is left out: a linked profile's changes when the link is renamed."""
    walk_root = long_root(plugin_dir)
    entries = ["/".join(plugin_dir.parts[-2:])]
    for root, dirs, files in os.walk(walk_root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(files):
            if name.endswith(".py") or name in ("plugin.yaml", "plugin.yml"):
                path = os.path.join(root, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                entries.append(f"{os.path.relpath(path, walk_root)}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha1("\n".join(entries).encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def import_into_layer(plugin_dir: Path, source: str, base_name: str) -> None:
    """Import *plugin_dir* into the layer being scanned unless that exact tree is already live there; an
    updated tree replaces the live one only once it imported completely.

    One thread imports a given tree; a second thread scanning the same home meanwhile must not import it too
    (it would find the module already in ``sys.modules``, still executing into the first thread's staging
    layer, and publish its own EMPTY staging layer over those registrations), so it waits for that import
    instead. The wait is bounded and no lock is held while plugin code runs: the importing thread may block
    on a module lock the waiting thread holds (a plugin importing ``hermes_cli.auth`` while the waiter is
    mid-``import hermes_cli.auth``, whose import lists providers), a cycle the import system cannot see.
    A waiter that gives up publishes nothing, so the importer's registrations still land when it completes.
    """
    import providers as P

    layer = P._REGISTRATION_TARGET.get()
    fingerprint = tree_fingerprint(plugin_dir)
    module_name = f"{base_name}_{fingerprint}"
    with _in_flight_lock:  # guards the table only; never held across an import or a wait
        live = layer.trees.get(base_name)
        if live is not None and live[0] == fingerprint:
            _clear_incomplete(layer, base_name, plugin_dir)
            return  # read under the table lock: an importer publishes before it leaves the table
        in_flight = _in_flight.get(module_name)
        if in_flight is None:
            done = threading.Event()
            _in_flight[module_name] = (done, threading.get_ident())
    if in_flight is not None:
        done, importer = in_flight
        # The importer is this thread when the plugin's own import re-enters the scan of its home: that
        # outer import publishes on completion.
        if importer != threading.get_ident() and not done.wait(_IMPORT_WAIT_SECONDS):
            logger.warning("Provider plugin %s is still importing on another thread after %ss; continuing "
                           "without it for this lookup", plugin_dir.name, _IMPORT_WAIT_SECONDS)
        return
    try:
        _import_and_publish(layer, plugin_dir, source, base_name, module_name, fingerprint, live)
    finally:
        with _in_flight_lock:
            del _in_flight[module_name]
        done.set()


def _clear_incomplete(layer, base_name: str, plugin_dir: Path) -> None:
    """The live tree's missing code is back unchanged: only what its own import recorded still holds."""
    if base_name in layer.incomplete:
        layer.errors.pop(plugin_dir.name, None)
        layer.errors.update(layer.publications[base_name].errors)


# Versioned module name (per home, plugin and tree) -> (set when its import finished, importing thread).
_in_flight: dict[str, tuple[threading.Event, int]] = {}
_in_flight_lock = threading.Lock()
# How long a scan waits for another thread's import of the same tree. Plugin imports take well under a
# second; the bound only matters in the lock-order cycle described in :func:`import_into_layer`.
_IMPORT_WAIT_SECONDS = 10.0
# Versioned module name -> (its package, the staging layer its completed import registered). The package
# stays in ``sys.modules`` once loaded, so a tree that comes back is replayed from here, not re-imported.
_completed: dict[str, tuple[object, object]] = {}


def _import_and_publish(layer, plugin_dir: Path, source: str, base_name: str, module_name: str,
                        fingerprint: str, live: tuple[str, str] | None) -> None:
    import providers as P

    tree = fingerprint, module_name
    completed = _completed.get(module_name)
    if completed is not None and sys.modules.get(module_name) is completed[0]:
        # This exact tree imported completely before and its package is still loaded (A, then B, then A's
        # bytes and mtimes restored): importing it again would be a no-op that registers nothing, so publish
        # what that import registered.
        staging = completed[1]
        _publish(layer, base_name, tree, staging)
        layer.errors.pop(plugin_dir.name, None)
        return
    staging = P._HomeLayer()
    token = P._REGISTRATION_TARGET.set(staging)
    try:
        # In-process code reads the frozen copy, made only on that path; the plugin host keeps the installed
        # path, the stable key of its extraction cache.
        P._import_user_module(plugin_dir, source, module_name, code_dir=lambda: _snapshot(plugin_dir, module_name))
    except OSError as exc:  # the frozen copy could not be made: keep serving the previous version
        logger.warning("Could not stage provider plugin %s: %s", plugin_dir.name, exc)
        staging.errors[plugin_dir.name] = f"{type(exc).__name__}: {exc}"
    finally:
        P._REGISTRATION_TARGET.reset(token)
    if module_name in sys.modules or module_name in staging.hosted:
        if module_name in sys.modules:
            _completed[module_name] = (sys.modules[module_name], staging)
        _publish(layer, base_name, tree, staging)
        # A hosted plugin can load with one of its profiles refused (plugins.isolation: host): that reason stays.
        if refused := staging.errors.get(plugin_dir.name):
            layer.errors[plugin_dir.name] = refused
        else:
            layer.errors.pop(plugin_dir.name, None)
        if live is not None:
            logger.info("Provider plugin %s changed on disk; new sessions use the updated version",
                        plugin_dir.name)
        return
    # A failed import leaves the previous version serving; drop what it half-loaded so a retry is clean.
    layer.published_names.pop(module_name, None)
    prefix = module_name + "."
    for name in [m for m in sys.modules if m.startswith(prefix)]:
        del sys.modules[name]
    if error := staging.errors.get(plugin_dir.name):
        layer.errors[plugin_dir.name] = error


def forget_home(home_digest: str) -> None:
    """Drop the packages of a home that is gone, imported and completed; its layer goes with them."""
    prefix = f"_hermes_user_provider_{home_digest}_"
    for name in [m for m in list(sys.modules) if m.startswith(prefix)]:
        sys.modules.pop(name, None)
    for name in [m for m in list(_completed) if m.startswith(prefix)]:
        _completed.pop(name, None)


def withdraw(layer, base_name: str) -> None:
    """Disabling is an empty publication, not a failed import. Forget the tree so it can return unchanged."""
    import providers as P

    if base_name in layer.trees:
        _publish(layer, base_name, None, P._HomeLayer())


def _publish(layer, base_name: str, tree: tuple[str, str] | None, staging) -> None:
    """Swap *base_name*'s registrations in *layer* for *staging*'s. Lookups take no lock, so a name kept by the
    new release is overwritten in place and the alias table is replaced whole: a reader sees the old entry or
    the new one, never neither. A first import keeps the scan's last-writer-wins order; a reload never takes a
    name another plugin currently owns, whether that lookup is the other plugin's name or its alias. Collisions
    are reported here, once, when a registration first takes a lookup: only here are the other plugins of the
    home and the process-wide registry both in view."""
    import providers as P

    with P._HOME_LAYERS_LOCK:
        live = layer.trees.get(base_name)
        previous = {n for n, owner in layer.owner.items() if owner == base_name}
        if tree is None:
            layer.publications.pop(base_name, None)
        else:
            layer.publications[base_name] = staging
            # Compared with pool names, which fold case. A tree with a refused profile did not load whole.
            if staging.errors:
                layer.published_names.pop(tree[1], None)
            else:
                layer.published_names[tree[1]] = frozenset(
                    name.strip().lower() for name in (*staging.registry, *staging.aliases))
        taken = set()
        for name, profile in staging.registry.items():
            if live is not None and layer.owner.get(name, base_name) != base_name:
                continue
            if layer.owner.get(name, base_name) != base_name:
                taken.add(name)
            if name not in previous:
                P.warn_name_collision(name, profile, P._REGISTRY | layer.registry, P._ALIASES | layer.aliases)
            layer.registry[name] = profile
            layer.owner[name] = base_name
        # Aliases go with their owner's registrations: one the new release dropped, or one whose name another
        # plugin took over, stops resolving.
        aliases = {a: t for a, t in layer.aliases.items()
                   if t not in previous | taken and (live is not None or a not in staging.registry)}
        for alias, target in staging.aliases.items():
            if layer.owner.get(target) != base_name:
                continue
            # On reload, keep aliases this plugin already owns, but don't take another plugin's lookup.
            claimed = layer.aliases.get(alias, alias)
            if live is not None and layer.owner.get(claimed, base_name) != base_name:
                continue
            if layer.aliases.get(alias) != target and alias not in staging.registry:  # else its import said so
                P.warn_alias_collision(alias, target, P._REGISTRY | layer.registry, P._ALIASES | aliases)
            aliases[alias] = target
        for name in previous - staging.registry.keys():
            # Unchanged packages skip import, so restore the most recent surviving publisher here.
            for owner, publication in reversed(layer.publications.items()):
                if name in publication.registry:
                    layer.registry[name] = publication.registry[name]
                    layer.owner[name] = owner
                    for alias, target in publication.aliases.items():
                        if target == name:
                            aliases.setdefault(alias, name)
                    break
            else:
                layer.registry.pop(name, None)
                del layer.owner[name]
                # The name may have been another plugin's alias before this one took it.
                for owner, publication in reversed(layer.publications.items()):
                    target = publication.aliases.get(name)
                    if target is not None and layer.owner.get(target) == owner:
                        aliases.setdefault(name, target)
                        break
        layer.aliases = aliases
        if live is not None:
            layer.hosted.discard(live[1])
        if tree is None:
            layer.trees.pop(base_name, None)
        else:
            layer.hosted.update(staging.hosted)
            layer.trees[base_name] = tree
        P._REGISTRY_GENERATION += 1
