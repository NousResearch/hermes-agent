"""The freedesktop.org Trash specification (1.0): put, list and restore.

Every move is one ``rename`` inside a single volume, so nothing is ever copied and then unlinked:
when an item's volume has no trash Hermes may use, the move is refused and the item stays where it
is. A symbolic link is trashed as the link; its target is never touched.
"""

from __future__ import annotations

import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote

_INFO_SUFFIX = ".trashinfo"


class TrashError(Exception):
    """An item could not be moved to or restored from the Trash; nothing was changed."""


class TrashUnavailableError(TrashError):
    """The item's volume has no trash Hermes may use, so it was left in place."""


class TrashPartialError(TrashError):
    """A move failed after earlier items of the same request were already moved to the Trash."""

    def __init__(self, message: str, moved: list[TrashedItem], left: list[Path]):
        super().__init__(message)
        self.moved = moved  # in the Trash, each still restorable
        self.left = left  # the failed item and every later one, untouched


@dataclass(frozen=True)
class TrashRoot:
    """A trash directory (``files/`` + ``info/``) and the directory its relative paths start from."""

    path: Path
    topdir: Path | None  # None: the home trash, which records absolute paths

    @property
    def files(self) -> Path:
        return self.path / "files"

    @property
    def info(self) -> Path:
        return self.path / "info"


@dataclass(frozen=True)
class TrashedItem:
    original: Path
    trashed: Path
    info: Path
    deleted_at: str


def item_path(raw: str) -> Path:
    """Absolute path naming the item itself: parents resolved, the last component (a link) kept."""
    absolute = os.path.abspath(os.path.expanduser(raw))
    return Path(os.path.realpath(os.path.dirname(absolute))) / os.path.basename(absolute)


def home_trash() -> TrashRoot:
    data_home = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return TrashRoot(Path(data_home) / "Trash", None)


def _existing_ancestor(path: Path) -> Path:
    while not os.path.lexists(path):
        path = path.parent
    return path


def _device(path: Path) -> int:
    return os.lstat(path).st_dev


def mount_point(path: Path) -> Path:
    """The top directory of the volume holding ``path`` (walks up while the device stays the same)."""
    path = _existing_ancestor(path)
    device = _device(path)
    while path.parent != path and _device(path.parent) == device:
        path = path.parent
    return path


def _private_dir(path: Path, *, parents: bool = False) -> bool:
    """True when ``path`` is (or was just created as) a real directory owned by this user."""
    try:
        path.mkdir(mode=0o700, parents=parents, exist_ok=True)
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()  # windows-footgun: ok — command.py refuses win32 first


def _usable(root: TrashRoot) -> bool:
    # Only the home trash may create its parents (``~/.local/share``); a volume's ``.Trash`` must exist.
    home = root.topdir is None
    return _private_dir(root.path, parents=home) and _private_dir(root.files) and _private_dir(root.info)


def _topdir_roots(topdir: Path) -> list[TrashRoot]:
    """The spec's two per-volume trashes, admin-made ``$topdir/.Trash/$uid`` first."""
    uid = str(os.getuid())  # windows-footgun: ok — command.py refuses win32 first
    roots = []
    shared = topdir / ".Trash"
    try:
        info = os.lstat(shared)
    except OSError:
        info = None
    # The spec allows the shared dir only as a real, sticky directory; anything else is skipped.
    if info and stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_ISVTX:
        roots.append(TrashRoot(shared / uid, topdir))
    roots.append(TrashRoot(topdir / f".Trash-{uid}", topdir))
    return roots


def trash_root_for(item: Path) -> TrashRoot:
    """The trash this item moves into without leaving its volume, or ``TrashUnavailableError``."""
    item_device = _device(item)
    home = home_trash()
    if _device(_existing_ancestor(home.path)) == item_device:
        if _usable(home):
            return home
        raise TrashUnavailableError(f"the Trash at {home.path} cannot be used, so {item} was left in place")
    topdir = mount_point(item)
    for root in _topdir_roots(topdir):
        if _usable(root) and _device(root.path) == item_device:
            return root
    raise TrashUnavailableError(f"the volume at {topdir} has no usable Trash, so {item} was left in place")


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _check_movable(item: Path) -> None:
    if not os.path.lexists(item):
        raise TrashError(f"{item} does not exist")
    if item == mount_point(item):
        raise TrashError(f"{item} is the top of a volume and cannot be moved to the Trash")
    if item == Path(os.path.expanduser("~")).resolve():
        raise TrashError("the home folder cannot be moved to the Trash")
    for root in (home_trash(), *_topdir_roots(mount_point(item))):
        if _within(item, root.path):
            raise TrashError(f"{item} is already in the Trash")


def _info_text(item: Path, root: TrashRoot) -> str:
    recorded = item.relative_to(root.topdir) if root.topdir else item
    when = time.strftime("%Y-%m-%dT%H:%M:%S")
    return f"[Trash Info]\nPath={quote(str(recorded), safe='/')}\nDeletionDate={when}\n"


def _reserve_name(item: Path, root: TrashRoot) -> tuple[str, int]:
    """Claim a free name by creating its ``.trashinfo`` exclusively (the spec's reservation)."""
    for n in range(1, 10_000):
        name = item.name if n == 1 else f"{item.name}.{n}"
        if os.path.lexists(root.files / name):
            continue
        try:
            fd = os.open(root.info / f"{name}{_INFO_SUFFIX}", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        return name, fd
    raise TrashError(f"no free name for {item.name} in {root.path}")


def _move(item: Path, root: TrashRoot) -> TrashedItem:
    name, fd = _reserve_name(item, root)
    info = root.info / f"{name}{_INFO_SUFFIX}"
    text = _info_text(item, root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.rename(item, root.files / name)
    except OSError as exc:
        info.unlink(missing_ok=True)
        raise TrashError(f"{item} could not be moved to the Trash ({exc.strerror or exc}); it was left in place") from exc
    return TrashedItem(item, root.files / name, info, text.rsplit("DeletionDate=", 1)[1].strip())


def put(raw_paths: list[str]) -> list[TrashedItem]:
    """Move every path to its volume's Trash. Every item is checked first, so one refusal moves none;
    a move failing after others succeeded raises ``TrashPartialError`` naming both groups."""
    items = [item_path(raw) for raw in raw_paths]
    plans = []
    for item in items:
        _check_movable(item)
        plans.append((item, trash_root_for(item)))
    moved: list[TrashedItem] = []
    for index, (item, root) in enumerate(plans):
        try:
            moved.append(_move(item, root))
        except TrashError as exc:
            if not moved:
                raise
            raise TrashPartialError(str(exc), moved, [left for left, _ in plans[index:]]) from exc
    return moved


def _parse_info(info: Path, root: TrashRoot) -> TrashedItem | None:
    fields = {}
    try:
        for line in info.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep:
                fields[key.strip()] = value.strip()
    except (OSError, UnicodeDecodeError):
        return None
    recorded = fields.get("Path")
    if not recorded:
        return None
    original = Path(unquote(recorded))
    if not original.is_absolute():
        if root.topdir is None:
            return None
        original = root.topdir / original
    trashed = root.files / info.name[: -len(_INFO_SUFFIX)]
    if not os.path.lexists(trashed):
        return None
    return TrashedItem(original, trashed, info, fields.get("DeletionDate", ""))


def _roots_near(paths: list[Path]) -> list[TrashRoot]:
    roots = [home_trash()]
    for path in paths:
        roots.extend(_topdir_roots(mount_point(path)))
    unique = {root.path: root for root in roots}
    return list(unique.values())


def list_items(near: list[str]) -> list[TrashedItem]:
    """Items in the home Trash and in the Trash of each volume holding a path in ``near``."""
    found = []
    for root in _roots_near([item_path(raw) for raw in near]):
        if not root.info.is_dir():
            continue
        for info in sorted(root.info.glob(f"*{_INFO_SUFFIX}")):
            item = _parse_info(info, root)
            if item:
                found.append(item)
    # DeletionDate has one-second resolution; the info file's own mtime orders items trashed together.
    return sorted(found, key=lambda item: (item.deleted_at, item.info.stat().st_mtime_ns))


def restore(raw_original: str) -> TrashedItem:
    """Put the most recently trashed item that came from ``raw_original`` back where it was."""
    original = item_path(raw_original)
    matches = [item for item in list_items([str(original.parent)]) if item.original == original]
    if not matches:
        raise TrashError(f"nothing from {original} is in the Trash")
    item = matches[-1]
    if os.path.lexists(original):
        raise TrashError(f"{original} already exists; move it away first, then restore")
    if not original.parent.is_dir():
        raise TrashError(f"the folder {original.parent} no longer exists; recreate it, then restore")
    try:
        os.rename(item.trashed, original)
    except OSError as exc:
        raise TrashError(f"{item.trashed} could not be restored ({exc.strerror or exc}); it is still in the Trash") from exc
    item.info.unlink(missing_ok=True)
    return item
