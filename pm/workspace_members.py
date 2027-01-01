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
import tomllib
from collections.abc import Iterator
from pathlib import Path

from pm.filesystem import long_root, native


def member_files(plugin_dir: Path) -> list[str]:
    """The build inputs below *plugin_dir*: sorted POSIX paths relative to it.

    A plugin dir that is a git checkout (its own ``.git``) gives what git keeps: tracked files and
    the untracked ones its ignore rules (``.gitignore``, ``.git/info/exclude``, and the user's
    global exclude file, which still applies here) admit, plus explicitly declared build inputs.
    Any other directory, or a Git that cannot answer, is walked. PM exclusions still apply, and
    symlinks are copied as links.
    """
    root = long_root(plugin_dir)
    listed = _git_listed(root)
    if listed is None:
        return sorted(_walked(root, root))
    manifest = root / "pyproject.toml"
    required = {"pyproject.toml"} if manifest.is_file() else set()
    if required:
        document = tomllib.loads(manifest.read_text(encoding="utf-8-sig"))
        required.update(document.get("build-system", {}).get("backend-path", []))
        project = document.get("project", {})
        for field in ("readme", "license"):
            metadata = project.get(field)
            if isinstance(metadata, dict) and isinstance(metadata.get("file"), str):
                required.add(metadata["file"])
            elif field == "readme" and isinstance(metadata, str):
                required.add(metadata)
        for pattern in project.get("license-files", []):
            relative = Path(pattern)
            if not relative.anchor and ".." not in relative.parts:
                required.update(path.relative_to(root).as_posix() for path in root.glob(pattern))
    return sorted(_selected_files(root, listed, required))


def _selected_files(root: Path, listed: list[str] | None, required: set[str]) -> set[str]:
    from pm.workspace import _member_ignored

    if listed is None:
        return set(_walked(root, root))

    files: set[str] = set()
    for name in set(listed) | required:
        relative = Path(name)
        if relative.anchor or ".." in relative.parts:
            continue
        if any(_member_ignored(root, [part]) for part in relative.parts):
            continue
        # Git can still index children of a directory since replaced by a symlink.
        if any((root / parent).is_symlink() for parent in relative.parents[:-1]):
            continue
        path = root / relative
        if path.is_symlink() or path.is_file():
            files.add(relative.as_posix())
        elif path.is_dir():
            if name not in required and (path / ".git").exists():
                # Git lists a submodule as one entry. Apply its own ignore rules.
                files.update((relative / child).as_posix() for child in _selected_files(path, _git_listed(path), set()))
            else:
                files.update(_walked(root, path))
    return files


def _git_listed(plugin_dir: Path) -> list[str] | None:
    if not (plugin_dir / ".git").exists():
        return None

    from hermes_cli._subprocess_compat import bounded_probe_run, noninteractive_repo_git_env

    plugin_dir = Path(native(plugin_dir))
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

    for directory, dirs, files in os.walk(top):
        ignored = set(_member_ignored(directory, dirs))
        dirs[:] = [name for name in dirs if name not in ignored]
        links = [name for name in dirs if os.path.islink(os.path.join(directory, name))]
        for name in [*links, *(set(files) - set(_member_ignored(directory, files)))]:
            yield (Path(directory) / name).relative_to(plugin_dir).as_posix()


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
