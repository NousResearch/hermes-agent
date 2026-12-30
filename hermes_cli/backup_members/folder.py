"""A folder held open while its entries are used, so that no path to them is looked up twice.

POSIX names the entries relative to the folder's descriptor. Windows has no such calls: there every folder
on the way is held open without delete sharing, which keeps it from being renamed or removed, and entries
keep their full paths. An empty held folder can still be turned into a junction in place, so ``check()``
looks at the held folders again: once one of them holds an entry that is open, it cannot be converted.
"""

from __future__ import annotations

import os
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

_WINDOWS = os.name == "nt"
_NO_LINK = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
# Search access is all a folder on the way needs, as when it is named in a path (O_PATH is Linux's spelling).
_FOLDER = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY)) | getattr(os, "O_DIRECTORY", 0) | _NO_LINK
# A scanner or indexer that has the new file open for a moment makes a Windows rename fail.
_RENAME_WAITS = (0.02, 0.05, 0.1, 0.2) if _WINDOWS else ()


def _open_held(path: str) -> int:
    """Windows: *path* itself, never what a link there leads to, opened so that it cannot be renamed or removed."""
    assert sys.platform == "win32"
    import _winapi
    import msvcrt

    open_reparse_point, backup_semantics = 0x00200000, 0x02000000
    share_read_write = 0x3  # not FILE_SHARE_DELETE
    handle = _winapi.CreateFile(path, _winapi.GENERIC_READ, share_read_write, 0, _winapi.OPEN_EXISTING,
                                open_reparse_point | backup_semantics, 0)
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def _enter(path: str, parent: int | None, create: bool) -> int:
    try:
        return _open_held(path) if _WINDOWS else os.open(path, _FOLDER, dir_fd=parent)
    except FileNotFoundError:
        if not create:
            raise
    with suppress(FileExistsError):  # made in the meantime; opening it says whether it is a folder
        os.mkdir(path, dir_fd=parent)
    return _enter(path, parent, create=False)


def _refuse_link(fd: int, path: Path) -> None:
    if getattr(os.fstat(fd), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f"a link has replaced {path.name}")


@dataclass(frozen=True)
class HeldFolder:
    path: Path
    held: tuple[tuple[int, Path], ...]  # the open folders, outermost first, ending with this one

    def _at(self, name: str) -> tuple[str, int | None]:
        """*name* in this folder, as the ``(path, dir_fd)`` pair the ``os`` calls take."""
        return (str(self.path / name), None) if _WINDOWS else (name, self.held[-1][0])

    def check(self) -> None:
        for fd, path in self.held if _WINDOWS else ():
            _refuse_link(fd, path)

    def open(self, name: str) -> BinaryIO:
        """The regular file *name* for reading."""
        path, folder = self._at(name)
        stream = open(path, "rb", opener=lambda p, flags: _open_held(p) if _WINDOWS else os.open(
            p, flags | _NO_LINK | os.O_NONBLOCK, dir_fd=folder))  # O_NONBLOCK: never wait for a FIFO's writer
        try:
            _refuse_link(stream.fileno(), self.path / name)
            self.check()
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError(f"{name} is not a regular file")
        except BaseException:
            stream.close()
            raise
        return stream

    def create(self, name: str) -> BinaryIO:
        """The new file *name* for writing. Call ``check()`` before giving it content."""
        path, folder = self._at(name)
        return open(path, "xb", opener=lambda p, flags: os.open(p, flags | _NO_LINK, 0o600, dir_fd=folder))

    def stat(self, name: str) -> os.stat_result | None:
        path, folder = self._at(name)
        try:
            return os.stat(path, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def replace(self, source: str, target: str) -> None:
        (old, folder), (new, _) = self._at(source), self._at(target)
        for wait in _RENAME_WAITS:
            try:
                return os.replace(old, new, src_dir_fd=folder, dst_dir_fd=folder)
            except PermissionError:
                time.sleep(wait)
        os.replace(old, new, src_dir_fd=folder, dst_dir_fd=folder)

    def unlink(self, name: str) -> None:
        path, folder = self._at(name)
        os.unlink(path, dir_fd=folder)


@contextmanager
def held_folder(base: Path, below: tuple[str, ...], *, create: bool = False) -> Iterator[HeldFolder]:
    """``base/*below`` held open. Links in *base* are followed, one in *below* is an error; *create* makes
    the folders of *below* that are missing."""
    base = base.resolve()
    folder = HeldFolder(base, ())
    fds: list[int] = []
    try:
        for name in (None, *below):
            path, parent = (str(base), None) if name is None else folder._at(name)
            fd = _enter(path, parent, create)
            fds.append(fd)
            here = base if name is None else folder.path / name
            folder = HeldFolder(here, (*folder.held, (fd, here)))
            folder.check()
        yield folder
    finally:
        for fd in reversed(fds):
            os.close(fd)
