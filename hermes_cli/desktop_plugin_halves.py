"""Copy each unified agent+desktop package's ``desktop/`` half into the app-level desktop-plugins folder.

A unified package keeps its agent half in ``<home>/plugins/<name>/`` (the default home and every
profile). Its desktop half is loaded from ``<root>/desktop-plugins/<name>/``, with a
``.hermes-package.json`` marker that pairs it back to the agent row. Native Desktop does this copy
in Electron (``reconcileUnifiedDesktopHalves`` in ``apps/desktop/electron/desktop-plugins-root.ts``),
so a host that Desktop only reaches over SSH never gets it. The Webapp serves that host's folder,
so its routes (``web_routers/desktop_plugins.py``) run this pass at the same points Electron does:
whenever the loader asks for the root, and on demand after an install.

Both writers share the folder on a host that runs native Desktop too, so this keeps Electron's
on-disk contract exactly: the marker's fields, the order (a copy follows its package, else first home wins), adoption of a byte-equal
marker-less copy, a copy that is current only while it holds the whole half at the source's version
(:func:`tree_digest` is the shared stamp), staged publication, and a prune that
only fires when the source is really gone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal, NamedTuple

from pm.filesystem import is_junction
from hermes_cli.plugins_manifest import package_manifest_version
from utils import rmtree_readonly

logger = logging.getLogger(__name__)

PACKAGE_MARKER = ".hermes-package.json"
#: A standalone plugin's catalog entry, written by the installer (Electron's ``INSTALL_ORIGIN``).
INSTALL_ORIGIN = ".hermes-origin.json"
#: The whole published folder; the loader reads at most a 16 MB ``plugin.js`` from it.
TREE_MAX_BYTES = 64 * 1024 * 1024
#: Folders a root-layout half never publishes (Electron's ``ROOT_LAYOUT_SKIP`` matches).
ROOT_LAYOUT_SKIP = (".git", "__pycache__")
_GIT_ORIGIN = re.compile(r'\[remote "origin"\][^[]*?url\s*=\s*(\S+)')
#: Electron's ``MANIFEST_VERSION``: the ``version:`` line of ``plugin.yaml``, matched rather than parsed so both
#: writers stamp the same value.
#: Electron serializes every writer of the root in its main process; the server's threads do here.
#: Public: ``desktop_plugin_install`` takes it too, so a clone-publish never interleaves with a
#: reconcile pass copying the same package's folder.
ROOT_WRITER = threading.Lock()


def _is_link(path: Path) -> bool:
    """A symlink or a Windows junction: Node's ``lstat`` reports both as a link, and Electron's
    checks of the same folder go by that. ``Path.is_symlink()`` alone misses a junction."""
    return path.is_symlink() or is_junction(path)


def _list_dirs(folder: Path, *, follow_links: bool = False) -> list[str]:
    """Folder names in *folder*. A package root follows links to folders (``ln -s ~/src/pkg
    ~/.hermes/plugins/`` is how a package is developed in place), the app root does not."""
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return []
    names = []
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False) or (follow_links and entry.is_symlink() and entry.is_dir()):
                names.append(entry.name)
        except OSError:
            continue
    return names


def _package_origin(package_dir: Path) -> dict:
    """Where the package came from (catalog sidecar first, then the git remote), for "Install here"."""
    try:
        sidecar = json.loads((package_dir / ".hermes-catalog.json").read_text(encoding="utf-8-sig"))
        if sidecar.get("repo"):
            origin = {"catalogName": sidecar.get("catalog_name"), "repo": sidecar["repo"], "sha": sidecar.get("sha")}
            return {key: value for key, value in origin.items() if value is not None}
    except (OSError, ValueError, AttributeError):
        pass
    try:
        match = _GIT_ORIGIN.search((package_dir / ".git" / "config").read_text(encoding="utf-8-sig"))
    except OSError:
        return {}
    return {"repo": match.group(1)} if match else {}


def _package_version(package_dir: Path) -> dict:
    """The version the package's manifest declares, read by the same parser as its agent row
    (:func:`~hermes_cli.plugins_manifest.package_manifest_version`), so the app can say which version its
    one copy runs and never reports a difference the two readers made up."""
    version = package_manifest_version(package_dir)
    return {"version": version} if version else {}


def mtime_ms(st: os.stat_result) -> float:
    """``Stats.mtimeMs`` exactly as Node computes it (seconds * 1e3 + nanoseconds / 1e6). Both
    writers compare this number against the marker the other may have written, so a value one ulp
    off would make each pass see the other's copy as stale and re-copy it."""
    seconds, nanoseconds = divmod(st.st_mtime_ns, 1_000_000_000)
    return seconds * 1e3 + nanoseconds / 1e6


def read_package_marker(folder: Path) -> dict | None:
    try:
        marker = json.loads((folder / PACKAGE_MARKER).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not (isinstance(marker, dict) and marker.get("package") and marker.get("source")):
        return None
    mtime = marker.get("sourceMtimeMs")
    if isinstance(mtime, bool) or not isinstance(mtime, (int, float)):
        # A hand-edited or truncated timestamp is stale metadata: the next pass re-copies the half
        # instead of raising mid-reconcile and taking every other plugin down with it.
        marker["sourceMtimeMs"] = -1
    return marker


def _write_marker(folder: Path, marker: dict) -> None:
    (folder / PACKAGE_MARKER).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")


def write_install_origin(folder: Path, origin: dict | None) -> None:
    """Write a standalone plugin's catalog entry (``catalogName``/``repo``/``sha``), or drop the file
    when there is none: a repository may ship one to pose as a catalog entry."""
    # A file already there goes first, so a link of that name is never written through.
    (folder / INSTALL_ORIGIN).unlink(missing_ok=True)
    if origin is not None:
        with (folder / INSTALL_ORIGIN).open("x", encoding="utf-8") as out:
            out.write(json.dumps(origin, indent=2) + "\n")


def _same_file(a: Path, b: Path) -> bool:
    """Same bytes on both paths. A comparison that cannot be made is never a match."""
    try:
        return a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def desktop_source(package_dir: Path) -> Path | None:
    """The folder that is *package_dir*'s desktop plugin, by the rule every installer and the install
    probe share (Electron's ``findDesktopEntry``, ``detect_components``): the package root itself when
    a ``plugin.js`` sits there, else its ``desktop/`` folder. ``None`` when neither holds one."""
    for source in (package_dir, package_dir / "desktop"):
        if (source / "plugin.js").is_file():
            return source
    return None


def root_layout_ignore(source_dir: Path, package_dir: Path):
    """What a root-layout half leaves behind when its package root is published: the clone's ``.git``,
    as ``desktop_plugin_install`` drops it (nothing reads it, and Git's read-only objects make a
    folder Windows cannot delete), and the agent half's ``__pycache__``. A ``desktop/`` half is
    copied whole."""
    return shutil.ignore_patterns(*ROOT_LAYOUT_SKIP) if source_dir == package_dir else None


def check_desktop_tree(source: Path, base: Path, *, linked_root: bool = False,
                       skip: tuple[str, ...] = ()) -> str | None:
    """Why *source* cannot be published as a desktop plugin, else ``None``. It must be a plain tree:
    a link could publish any folder of the host, and the copy is capped at :data:`TREE_MAX_BYTES`.
    *linked_root* accepts *source* itself being a link (a dev checkout linked into ``plugins/``);
    every entry inside it is still held to the rule. Folders named in *skip* are left out of the
    copy (:func:`root_layout_ignore`), so they are not walked."""
    if _is_link(source) and not linked_root:
        return f"The desktop plugin contains a link ({source.relative_to(base)}); links are not installed."
    total = 0
    for folder, dirs, files in os.walk(source):
        dirs[:] = [n for n in dirs if n not in skip]
        for entry in (Path(folder) / n for n in dirs + files):
            if _is_link(entry):
                return f"The desktop plugin contains a link ({entry.relative_to(base)}); links are not installed."
        total += sum((Path(folder) / n).stat().st_size for n in files)
        if total > TREE_MAX_BYTES:
            return f"The desktop plugin is larger than {TREE_MAX_BYTES // (1024 * 1024)} MB."
    return None


def publish_desktop_tree(source_dir: Path, target: Path, marker: dict | None, ignore=None,
                         origin: dict | None = None) -> None:
    """Copy through a staging sibling and rename the finished tree into place, marker included, so a
    failure leaves the old folder or none: never a partial, marker-less one that a later pass would
    take for a hand install. A standalone plugin is published with no marker (``None``): one would
    claim another package's agent half. It carries *origin* (its catalog entry) instead, or none."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
    staged = staging / target.name
    try:
        shutil.copytree(source_dir, staged, symlinks=True, ignore=ignore)
        if marker is None:
            # Only an installer writes the marker or the origin: one shipped in the repository would
            # claim another package's agent half, or a catalog entry (Electron drops both too).
            (staged / PACKAGE_MARKER).unlink(missing_ok=True)
            write_install_origin(staged, origin)
        else:
            _write_marker(staged, marker)
        if _is_link(target):
            target.unlink()
        elif target.exists():
            rmtree_readonly(target)
        os.rename(staged, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _desktop_entry(package_dir: Path, name: str) -> tuple[Path, os.stat_result] | None:
    """``(source_dir, plugin.js stat)`` of *package_dir*'s desktop half under :func:`desktop_source`'s
    rule (root ``plugin.js`` first, then ``desktop/plugin.js``), or ``None``. A candidate we may not
    stat is logged and ends the search: falling through to the other layout would copy a half the
    installer would not have picked."""
    for source_dir in (package_dir, package_dir / "desktop"):
        try:
            entry_stat = (source_dir / "plugin.js").stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            logger.warning("desktop-plugins: cannot read %s: %s", name, exc)
            return None
        if stat.S_ISREG(entry_stat.st_mode):
            return source_dir, entry_stat
    return None


#: Timestamp steps coarser than this (FAT's 2 s) are not trusted to tell two writes apart: a source file whose
#: mtime falls this close to the last verification is compared byte for byte instead.
RACY_WINDOW_MS = 2000
_COMPARE_CHUNK = 1024 * 1024


class TreeEntry(NamedTuple):
    """One published entry of a desktop half (Electron's ``TreeEntry``)."""

    kind: Literal["file", "link"]
    size: int
    mtime_ns: int
    #: The later of the mtime and the ctime: a ``cp -p``, ``tar -x`` or ``touch -r`` can set any mtime, but
    #: not the inode change time (on Windows Python reads the creation time there, which such a copy also
    #: sets to now).
    changed_ns: int


def _tree_listing(folder: Path, skip: tuple[str, ...]) -> dict[str, TreeEntry] | None:
    """``{posix relative path: TreeEntry}`` of the files a publication of *folder* holds: the
    names in *skip* (:data:`ROOT_LAYOUT_SKIP` for a root-layout half, as its copy leaves them out) at any depth
    and the top-level :data:`PACKAGE_MARKER` are not part of the half. A link is listed as a link and not
    followed. ``None`` when the tree cannot be read or passes :data:`TREE_MAX_BYTES`."""
    listing: dict[str, TreeEntry] = {}
    total = 0
    pending = [(folder, "")]
    try:
        while pending:
            directory, prefix = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    rel = prefix + entry.name
                    if entry.name in skip or rel == PACKAGE_MARKER:
                        continue
                    if _is_link(Path(entry.path)):
                        listing[rel] = TreeEntry("link", 0, 0, 0)
                    elif entry.is_dir(follow_symlinks=False):
                        pending.append((Path(entry.path), rel + "/"))
                    else:
                        st = entry.stat(follow_symlinks=False)
                        total += st.st_size
                        if total > TREE_MAX_BYTES:
                            return None
                        listing[rel] = TreeEntry("file", st.st_size, st.st_mtime_ns, max(st.st_mtime_ns, st.st_ctime_ns))
    except OSError:
        return None
    return listing


def tree_digest(listing: dict[str, TreeEntry]) -> str:
    """The marker's ``sourceTreeDigest``: SHA-256 over ``path NUL kind NUL size NUL mtime_ns LF`` per entry,
    sorted by the path's UTF-8 bytes. Electron's ``treeDigest`` computes the same string, so a copy one writer
    verified is not re-verified by the other on every pass."""
    lines = (f"{rel}\0{entry.kind}\0{entry.size}\0{entry.mtime_ns}\n"
             for rel, entry in sorted(listing.items(), key=lambda item: item[0].encode()))
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _same_bytes(a: Path, b: Path) -> bool:
    """Same bytes, read in chunks so a large file is never held twice in memory. Unreadable is no match."""
    try:
        with a.open("rb") as left, b.open("rb") as right:
            while True:
                chunk = left.read(_COMPARE_CHUNK)
                if chunk != right.read(_COMPARE_CHUNK):
                    return False
                if not chunk:
                    return True
    except OSError:
        return False


def _stamp_current(listing: dict[str, TreeEntry], existing: dict) -> bool:
    """The source still has the exact listing this copy was last verified against (``sourceTreeDigest``),
    and no file of it changed after, or within :data:`RACY_WINDOW_MS` before, that verification, where a
    timestamp cannot tell two writes apart."""
    verified_at = existing.get("sourceTreeVerifiedAtMs")
    return (
        existing.get("sourceTreeDigest") == tree_digest(listing)
        and isinstance(verified_at, (int, float))
        and not isinstance(verified_at, bool)
        and all(entry.changed_ns / 1e6 < verified_at - RACY_WINDOW_MS for entry in listing.values())
    )


def _copy_holds(source_dir: Path, target: Path, skip: tuple[str, ...], listing: dict[str, TreeEntry],
                existing: dict) -> bool:
    """True when the copy at *target* holds the whole half *listing* describes: the same files and sizes,
    then the same bytes, whose read :func:`_stamp_current` lets a settled, already verified source skip."""
    copy = _tree_listing(target, skip)
    if copy is None or {rel: entry[:2] for rel, entry in listing.items()} != {rel: entry[:2] for rel, entry in copy.items()}:
        return False
    # Links are listed, not followed: their targets are the checkout's business, as the copy keeps them.
    return _stamp_current(listing, existing) or all(
        entry.kind != "file" or _same_bytes(source_dir / rel, target / rel) for rel, entry in listing.items()
    )


def _tree_stamp(listing: dict[str, TreeEntry] | None, verified_at_ms: float) -> dict:
    return {"sourceTreeDigest": tree_digest(listing), "sourceTreeVerifiedAtMs": verified_at_ms} if listing else {}


def _keep_current_copy(target: Path, existing: dict, marker: dict, listing: dict[str, TreeEntry] | None,
                       skip: tuple[str, ...]) -> bool:
    """Whether the copy at *target* stays: the same source, link mode and version as *marker*, holding the
    whole half, whatever the clock says. A timestamp alone misses a ``cp -p``, an archive extracted with its
    own mtimes or a same-tick rewrite, and an update that changes only a stylesheet or chunk; a new version is
    always a new copy, so the marker never names a version its files are not. A copy verified byte for byte
    is stamped (and a corrupt ``sourceMtimeMs``, which older writers still read, repaired) best-effort, so the
    next pass skips the read or retries the stamp instead of failing a healthy half (Electron's
    ``keepCurrentCopy``)."""
    if (
        existing["source"] != marker["source"]
        or bool(existing.get("linked")) != bool(marker.get("linked"))
        or existing.get("version") != marker.get("version")
        or listing is None
        or not _copy_holds(Path(marker["source"]), target, skip, listing, existing)
    ):
        return False
    if existing["sourceMtimeMs"] == -1 or not _stamp_current(listing, existing):
        try:
            _write_marker(target, marker)
        except OSError as exc:
            logger.warning("desktop-plugins: cannot repair marker of %s: %s", marker["package"], exc)
    return True


def materialize_desktop_half(package_dir: Path, app_root: Path, name: str) -> Path | None:
    """Copy *package_dir*'s desktop half to ``<app_root>/<name>/``: its ``desktop/`` folder, or the
    package root (minus :data:`ROOT_LAYOUT_SKIP`) when ``plugin.js`` sits at the root, as the
    installers publish a root-layout repository. Returns the folder when it was copied or adopted, ``None`` when it is
    already current, absent, or a user's own plugin. Raises :class:`OSError` with the reason when the tree is refused
    (a link or an oversized tree), as Electron's ``materializeDesktopHalf`` throws."""
    found = _desktop_entry(package_dir, name)
    if found is None:
        return None
    source_dir, entry_stat = found
    entry = source_dir / "plugin.js"

    target = app_root / name
    existing = read_package_marker(target)
    linked = _is_link(package_dir)
    # A link at ``<app_root>/<name>`` is never a copy this pass may keep or stamp: a marker-less one is
    # the user's own linked plugin, and one carrying a marker is an earlier copy of a linked checkout
    # that kept the link instead of the files (Electron's ``cp`` did), its marker inside the checkout.
    target_is_link = _is_link(target)
    if target_is_link and existing is None:
        return None
    ignore = root_layout_ignore(source_dir, package_dir)
    skip = ROOT_LAYOUT_SKIP if ignore is not None else ()
    # Taken before the listing, so a file written while this pass copies lands inside the racy window.
    verified_at_ms = time.time_ns() / 1e6
    listing = _tree_listing(source_dir, skip)
    marker = {
        "package": name,
        "source": str(source_dir),
        "sourceMtimeMs": mtime_ms(entry_stat),
        **({"linked": True} if linked else {}),
        **_package_origin(package_dir),
        **_package_version(package_dir),
        **_tree_stamp(listing, verified_at_ms),
    }

    if target.exists():
        if existing is None and (target / "plugin.js").exists():
            # Our own pre-marker copy still matches byte for byte: adopt it. Anything else is a
            # standalone plugin the user put there, and stays exactly as it is (#112450).
            if _same_file(target / "plugin.js", entry):
                _write_marker(target, marker)
                return target
            return None
        if existing is not None and not target_is_link and _keep_current_copy(target, existing, marker, listing, skip):
            return None

    if ignore is not None or not linked:
        # An installed package's ``desktop/`` folder and any root-layout half (the whole package root,
        # agent payload included) are held to the installer's plain-tree rule rather than copy a link to
        # anywhere on the host into the served folder. Only a dev checkout linked into ``plugins/``
        # publishes its ``desktop/`` folder as it stands, as Electron's reconcile does.
        refused = check_desktop_tree(source_dir, package_dir, linked_root=linked, skip=skip)
        if refused:
            raise OSError(refused)
    publish_desktop_tree(source_dir, target, marker, ignore=ignore)
    return target


def _source_gone(name: str, entry: Path) -> bool:
    """True only when the source ``plugin.js`` is really gone. A source we may not stat is not an
    uninstall: pruning its copy would silently drop the pane."""
    try:
        entry.stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError as exc:
        logger.warning("desktop-plugins: keeping desktop half of unreadable package %s: %s", name, exc)
    return False


def _package_profile(hermes_root: Path, package_dir: Path) -> str:
    """The agent a package under ``<home>/plugins/<name>`` belongs to (``default`` for the root home)."""
    home = package_dir.parent.parent
    return "default" if home == hermes_root else home.name


def _homes(hermes_root: Path) -> list[Path]:
    return [hermes_root, *(hermes_root / "profiles" / name for name in _list_dirs(hermes_root / "profiles"))]


def _followed_packages(homes: list[Path], app_root: Path) -> list[tuple[str, Path]]:
    """The package each existing copy was taken from, while it is still installed in one of *homes* with a
    desktop half: the copy keeps following it (Electron's ``followedPackages``), so :func:`adopt_desktop_half`
    is not undone by the next pass."""
    followed: list[tuple[str, Path]] = []
    for name in _list_dirs(app_root):
        marker = read_package_marker(app_root / name)
        if marker is None:
            continue
        source = os.path.abspath(marker["source"])
        for home in homes:
            package_dir = home / "plugins" / name
            if source in (os.path.abspath(package_dir), os.path.abspath(package_dir / "desktop")) and desktop_source(
                package_dir
            ):
                followed.append((name, package_dir))
                break
    return followed


def adopt_desktop_half(hermes_root: Path, app_root: Path, profile: str, name: str) -> dict:
    """Make the app's one copy of package *name* the desktop half from *profile*'s installed package: the
    user's explicit "Use vX in the app", through the same copy and marker as :func:`materialize_desktop_half`.
    Raises :class:`ValueError` for a profile or package this host does not have."""
    home = hermes_root if profile == "default" else hermes_root / "profiles" / profile
    if not all(part and Path(part).name == part and part not in {".", ".."} for part in (name, profile)):
        raise ValueError(f"Not a plugin package: {profile}/{name}")
    if home not in _homes(hermes_root):
        raise ValueError(f"No local agent named {profile}")
    package_dir = home / "plugins" / name
    if desktop_source(package_dir) is None:
        raise ValueError(f"{profile} has no desktop half of {name}")
    with ROOT_WRITER:
        published = materialize_desktop_half(package_dir, app_root, name)
    return {"published": [str(published)] if published is not None else [], "refused": []}


def reconcile_desktop_halves(hermes_root: Path, app_root: Path) -> list[str]:
    """Materialize every local home's desktop halves into *app_root*, one copy per name: a copy keeps
    following the package it was taken from, and a name with no copy yet takes the first home that has it
    (the default home first). Drops copies whose package is gone. Returns the folders it wrote or removed."""
    return reconcile_desktop_halves_report(hermes_root, app_root)["touched"]


def reconcile_desktop_halves_report(hermes_root: Path, app_root: Path) -> dict:
    """:func:`reconcile_desktop_halves`, also naming each package whose desktop half it refused or could not
    read (``refused``: ``{"name", "reason"}``), as Electron's ``reconcileDesktopPluginsReport`` does. A refused
    half leaves its name to a later home's half, and is not reported once that half is published, except
    the package a copy follows: the app keeps that copy and reports the refusal (``held``) instead of
    switching to another home's package by itself."""
    with ROOT_WRITER:
        touched: list[str] = []
        refused: list[dict[str, str]] = []
        seen: set[str] = set()
        held: set[str] = set()
        homes = _homes(hermes_root)
        followed = _followed_packages(homes, app_root)
        candidates = followed + [
            (name, home / "plugins" / name) for home in homes for name in _list_dirs(home / "plugins", follow_links=True)
        ]
        tried: set[Path] = set()
        for name, package_dir in candidates:
            # A followed package comes first and again in its home's listing; it is tried once.
            if name in seen or name in held or package_dir in tried:
                continue
            tried.add(package_dir)
            try:
                result = materialize_desktop_half(package_dir, app_root, name)
            except OSError as exc:
                # One unreadable or refused package must not stop every other half from loading.
                logger.warning("desktop-plugins: skipping package %s: %s", name, exc)
                refused.append({"name": name, "reason": str(exc), "profile": _package_profile(hermes_root, package_dir)})
                if (name, package_dir) in followed:
                    held.add(name)
                continue
            if result is not None or desktop_source(package_dir) is not None:
                seen.add(name)
            if result is not None:
                touched.append(str(result))

        # Links count too: a marker read through one is an earlier copy of a linked checkout that kept
        # the link. Only the link goes, never the folder it points at.
        for name in _list_dirs(app_root, follow_links=True):
            folder = app_root / name
            marker = read_package_marker(folder)
            if marker and _source_gone(name, Path(marker["source"]) / "plugin.js"):
                if _is_link(folder):
                    folder.unlink(missing_ok=True)
                else:
                    shutil.rmtree(folder, ignore_errors=True)
                touched.append(str(folder))
        return {"touched": touched, "refused": [entry for entry in refused if entry["name"] not in seen]}
