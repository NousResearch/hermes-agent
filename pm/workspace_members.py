"""What a dependency generation copies of each member bound to its tree, and the copy.

A generation snapshots every such member (``pm/workspace.py::_workspace_member``). Two things made
each one cost gigabytes (#154442): the snapshot of a plugin checkout carried its git-ignored
data, and the copy wrote new blocks where the filesystem can share them.
"""

from __future__ import annotations

import functools
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

from pm.filesystem import long_root


def member_files(plugin_dir: Path) -> list[str]:
    """The build inputs below *plugin_dir*: sorted POSIX paths relative to it.

    A plugin dir that is a git checkout (its own ``.git``) gives what git keeps: tracked files and
    the untracked ones its ignore rules (``.gitignore``, ``.git/info/exclude``, and the user's
    global exclude file, which still applies here) admit. A
    development checkout's ignored notes, renders and worktrees are not build inputs. Any other
    dir, or a git that cannot answer, is walked. Either way the PM exclusions apply, and a symlink
    is one entry that is never followed.
    """
    from pm.workspace import _member_ignored

    listed = _git_listed(plugin_dir) if (plugin_dir / ".git").exists() else None
    files: set[str] = set()
    for relative in [""] if listed is None else listed:
        parts = Path(relative).parts
        if any(_member_ignored(plugin_dir, [part]) for part in parts):
            continue
        path = plugin_dir / relative
        # The index still lists files under a directory since replaced by a link; copying one
        # would write through the recreated link onto the source and truncate it.
        if any((plugin_dir / parent).is_symlink() for parent in Path(relative).parents[:-1]):
            continue
        if relative and (path.is_symlink() or path.is_file()):
            files.add(Path(relative).as_posix())
        elif path.is_dir():  # git lists submodules as one directory entry
            if relative and (path / ".git").exists():
                # Honor the nested checkout's own ignores rather than copying its runtime data.
                files.update((Path(relative) / child).as_posix() for child in member_files(path))
            else:
                files.update(_walked(plugin_dir, path))
    return sorted(files)


def _git_listed(plugin_dir: Path) -> list[str] | None:
    from hermes_cli._subprocess_compat import bounded_probe_run, noninteractive_repo_git_env

    env = noninteractive_repo_git_env(plugin_dir)
    if env is None:
        return None
    proc = bounded_probe_run(
        ["git", "-C", str(plugin_dir), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        timeout=60, env=env, errors="surrogateescape",
    )
    if proc is None or proc.returncode != 0:
        return None
    return [entry.rstrip("/") for entry in proc.stdout.split("\0") if entry]


def _walked(plugin_dir: Path, top: Path) -> Iterator[str]:
    from pm.workspace import _member_ignored

    base = long_root(plugin_dir)
    for directory, dirs, files in os.walk(long_root(top)):
        ignored = set(_member_ignored(directory, dirs))
        dirs[:] = [name for name in dirs if name not in ignored]
        links = [name for name in dirs if os.path.islink(os.path.join(directory, name))]
        for name in [*links, *(set(files) - set(_member_ignored(directory, files)))]:
            yield (Path(directory) / name).relative_to(base).as_posix()


def copy_member(plugin_dir: Path, member: Path) -> None:
    """Snapshot the build inputs of *plugin_dir* into the fresh dir *member*."""
    source_root, member_root = long_root(plugin_dir), long_root(member)
    member_root.mkdir(parents=True)
    for relative in member_files(plugin_dir):
        source, target = source_root / relative, member_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            os.symlink(os.readlink(source), target)
        else:
            clone_file(source, target)


def clone_file(source, target):
    """``shutil.copy2`` that shares the data blocks where the filesystem can: ``clonefile(2)`` on
    APFS, ``FICLONE`` on Btrfs and XFS. Another volume or a filesystem without clones gets a copy."""
    if sys.platform == "darwin":
        cloned = _clonefile()(os.fsencode(source), os.fsencode(target), 0) == 0
    elif sys.platform.startswith("linux"):
        cloned = _ficlone(source, target)
    else:
        cloned = False
    if not cloned:
        shutil.copy2(source, target)
    return target


@functools.cache
def _clonefile():
    import ctypes

    # Like copy2, clonefile(2) also carries the mode, times, extended attributes and ACLs.
    function = ctypes.CDLL(None, use_errno=True).clonefile
    function.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
    function.restype = ctypes.c_int
    return function


_FICLONE = 0x40049409  # _IOW(0x94, 9, int), linux/fs.h


def _ficlone(source, target) -> bool:
    import fcntl

    with open(source, "rb") as reader, open(target, "wb") as writer:
        try:
            fcntl.ioctl(writer.fileno(), _FICLONE, reader.fileno())
        except OSError:
            return False  # the empty target is overwritten by the copy
    shutil.copystat(source, target)
    return True
