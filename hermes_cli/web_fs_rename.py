"""Server-backed local filesystem rename for POST /api/fs/rename.

Keeps rename validation, boundary checks, sensitive/live-DB admission, and atomic
no-replace rename out of the already-large ``web_routers/files.py`` router.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import platform
import sys
from pathlib import Path
from typing import Callable, Optional

from fastapi import HTTPException

from agent.file_safety import (
    get_nt_namespace_error,
    get_write_denied_error,
    is_write_approval_required,
)
from hermes_cli.sqlite_safe_read import LiveConnectionError, offline_file_access
from hermes_cli.web_server_files import ManagedFilesPolicy, _path_is_under
from hermes_constants import get_default_hermes_root, get_hermes_home
from pm.filesystem import is_junction

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_RENAME_EXCL = 0x00000004
_MAX_FOOTPRINT_ENTRIES = 10_000
_LINUX_SYS_RENAMEAT2 = {
    "x86_64": 316,
    "amd64": 316,
    "aarch64": 276,
    "arm64": 276,
    "riscv64": 276,
    "i386": 353,
    "i686": 353,
    "armv7l": 382,
    "ppc64": 357,
    "ppc64le": 357,
    "s390x": 347,
}


def validate_rename_name(raw_name: str) -> str:
    """Validate and normalize the replacement basename for an in-place rename."""
    if not isinstance(raw_name, str) or "\x00" in raw_name:
        raise HTTPException(status_code=400, detail="Invalid name")
    name = raw_name.strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise HTTPException(status_code=400, detail="Invalid name")
    return name


def _resolve_rename_source(raw_path: str, *, policy: ManagedFilesPolicy) -> Path:
    """Resolve *raw_path* lexically: canonicalize its parent chain while refusing
    traversal segments, relative paths, file: URLs, NT namespaces, and symlinked/junction parents."""
    if not isinstance(raw_path, str):
        raise HTTPException(status_code=400, detail="Invalid path")
    raw = raw_path
    if not raw or not raw.strip() or "\x00" in raw or raw.lstrip().lower().startswith("file:"):
        raise HTTPException(status_code=400, detail="Invalid path")
    if get_nt_namespace_error(raw, verb="Rename"):
        raise HTTPException(status_code=400, detail="Invalid path")
    if any(segment in {".", ".."} for segment in raw.replace("\\", "/").split("/")):
        raise HTTPException(status_code=400, detail="Invalid path")

    candidate = Path(raw)
    if not candidate.is_absolute() or candidate == candidate.parent or not candidate.name:
        raise HTTPException(status_code=400, detail="Invalid path")

    parent = candidate.parent
    probe = parent
    while probe != probe.parent:
        if is_junction(probe):
            raise HTTPException(status_code=400, detail="Cannot rename through a junction directory")
        if probe.is_symlink():
            raise HTTPException(status_code=400, detail="Cannot rename through a symbolic-link directory")
        probe = probe.parent

    if not parent.exists():
        raise HTTPException(status_code=404, detail="Parent directory not found")
    if not parent.is_dir():
        raise HTTPException(status_code=400, detail="Parent path is not a directory")

    target = parent.resolve() / candidate.name
    if policy.locked_root is not None:
        if not _path_is_under(policy.locked_root, target):
            raise HTTPException(status_code=403, detail="Path is outside allowed workspace")
        if target == policy.locked_root:
            raise HTTPException(status_code=400, detail="Refusing to rename a protected directory")
    return target


def _protected_roots(profile_home: Optional[Path], policy: ManagedFilesPolicy) -> list[Path]:
    roots: list[Path] = []
    candidates = [Path.home(), get_hermes_home(), get_default_hermes_root()]
    if profile_home is not None:
        candidates.append(profile_home)
    if policy.locked_root is not None:
        candidates.append(policy.locked_root)
    for root in candidates:
        try:
            resolved = root.resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if resolved not in roots:
            roots.append(resolved)
    return roots


def _check_protected_root(path: Path, roots: list[Path]) -> None:
    if path == path.parent:
        raise HTTPException(status_code=400, detail="Refusing to rename a protected directory")
    for root in roots:
        if path == root or _path_is_under(path, root):
            raise HTTPException(status_code=400, detail="Refusing to rename a protected directory")


def _check_locked_symlink_target(path: Path, locked_root: Optional[Path]) -> None:
    if locked_root is None or not path.is_symlink():
        return
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=403, detail="Refusing to rename symbolic link escaping allowed workspace")
    if not _path_is_under(locked_root, resolved):
        raise HTTPException(status_code=403, detail="Refusing to rename symbolic link escaping allowed workspace")


def _collect_footprint(target: Path) -> list[Path]:
    entries = [target]
    if target.is_symlink() or is_junction(target) or not target.is_dir():
        return entries

    def _on_walk_error(exc: OSError) -> None:
        raise _map_rename_oserror(exc) from exc

    for root, dirnames, filenames in os.walk(target, topdown=True, followlinks=False, onerror=_on_walk_error):
        root_path = Path(root)
        for name in (*dirnames, *filenames):
            entries.append(root_path / name)
            if len(entries) > _MAX_FOOTPRINT_ENTRIES:
                raise HTTPException(status_code=400, detail="Directory is too large to validate for rename")
        # Never descend into a Windows junction subdirectory during footprint traversal.
        dirnames[:] = [d for d in dirnames if not is_junction(root_path / d)]
    return entries


def _check_policy_on_path(
    path: Path,
    *,
    refuse_sensitive_write: Callable[[Path, str], None],
    locked_root: Optional[Path],
) -> None:
    _check_locked_symlink_target(path, locked_root)
    refuse_sensitive_write(path, str(path))
    if get_write_denied_error(str(path), entry=True) or is_write_approval_required(str(path)):
        raise HTTPException(status_code=403, detail="Access to sensitive files is not allowed")


def _try_linux_renameat2(src_b: bytes, dst_b: bytes, source: Path, destination: Path) -> bool:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is not None:
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = renameat2(_AT_FDCWD, src_b, _AT_FDCWD, dst_b, _RENAME_NOREPLACE)
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err not in (errno.ENOSYS, errno.EINVAL):
            raise OSError(err, os.strerror(err), str(source), None, str(destination))
        return False

    syscall = getattr(libc, "syscall", None)
    sys_nr = _LINUX_SYS_RENAMEAT2.get(platform.machine().lower())
    if syscall is not None and sys_nr is not None:
        syscall.argtypes = [
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        syscall.restype = ctypes.c_long
        ctypes.set_errno(0)
        rc = syscall(sys_nr, _AT_FDCWD, src_b, _AT_FDCWD, dst_b, _RENAME_NOREPLACE)
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err not in (errno.ENOSYS, errno.EINVAL):
            raise OSError(err, os.strerror(err), str(source), None, str(destination))
    return False


def _rename_noreplace(source: Path, destination: Path) -> None:
    """Rename *source* to *destination* without replacing an existing target."""
    if sys.platform == "win32":
        os.rename(source, destination)
        return

    src_b = os.fsencode(source)
    dst_b = os.fsencode(destination)

    if sys.platform.startswith("linux") and _try_linux_renameat2(src_b, dst_b, source, destination):
        return

    if sys.platform == "darwin":
        libsystem = ctypes.CDLL(None, use_errno=True)
        renamex_np = getattr(libsystem, "renamex_np", None)
        if renamex_np is not None:
            renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            renamex_np.restype = ctypes.c_int
            ctypes.set_errno(0)
            rc = renamex_np(src_b, dst_b, _RENAME_EXCL)
            if rc == 0:
                return
            err = ctypes.get_errno()
            if err not in (errno.ENOSYS, errno.ENOTSUP):
                raise OSError(err, os.strerror(err), str(source), None, str(destination))

    # Regular files and symlinks (including directory symlinks) use atomic link+unlink.
    if source.is_symlink() or not source.is_dir():
        os.link(source, destination, follow_symlinks=False)
        try:
            os.unlink(source)
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(destination)
            raise
        return
    # Never fall back to check-then-rename for directories: a competing writer could create
    # an empty destination directory between lexists() and os.rename(), which rename() would replace.
    not_sup = getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)
    raise OSError(not_sup, "Atomic directory rename is not supported on this filesystem", str(source))


def _map_rename_oserror(exc: OSError) -> HTTPException:
    if isinstance(exc, FileExistsError) or exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
        return HTTPException(status_code=409, detail="Path already exists")
    if exc.errno in (errno.EXDEV, errno.EBUSY):
        return HTTPException(status_code=409, detail=exc.strerror or "Could not rename path")
    if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
        return HTTPException(status_code=404, detail="Path not found")
    if isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EPERM):
        return HTTPException(status_code=403, detail="Permission denied")
    if exc.errno in {getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1), errno.ENOSYS}:
        return HTTPException(status_code=501, detail=exc.strerror or "Atomic rename is not supported on this filesystem")
    return HTTPException(status_code=400, detail=exc.strerror or str(exc) or "Could not rename path")


def _is_case_only_same_entry(source: Path, destination: Path) -> bool:
    """True when *destination* aliases *source* solely by case folding on a case-insensitive filesystem."""
    if source.name == destination.name or source.name.casefold() != destination.name.casefold():
        return False
    try:
        entries = os.listdir(source.parent)
    except OSError:
        return False
    if destination.name in entries or source.name not in entries:
        return False
    try:
        return os.path.samestat(os.lstat(source), os.lstat(destination))
    except OSError:
        return False


def rename_local(
    raw_path: str,
    raw_name: str,
    *,
    policy: ManagedFilesPolicy,
    profile_home: Optional[Path],
    refuse_sensitive_write: Callable[[Path, str], None],
) -> Path:
    """Validate and atomically rename *raw_path* to *raw_name* in the same parent directory."""
    name = validate_rename_name(raw_name)
    source = _resolve_rename_source(raw_path, policy=policy)
    destination = source.parent / name

    if policy.locked_root is not None and not _path_is_under(policy.locked_root, destination):
        raise HTTPException(status_code=403, detail="Path is outside allowed workspace")

    roots = _protected_roots(profile_home, policy)
    _check_protected_root(source, roots)
    _check_protected_root(destination, roots)

    if not os.path.lexists(source):
        raise HTTPException(status_code=404, detail="Path not found")

    footprint = _collect_footprint(source)
    for entry in footprint:
        _check_policy_on_path(entry, refuse_sensitive_write=refuse_sensitive_write, locked_root=policy.locked_root)
        mapped = destination if os.fspath(entry) == os.fspath(source) else destination / entry.relative_to(source)
        _check_policy_on_path(mapped, refuse_sensitive_write=refuse_sensitive_write, locked_root=policy.locked_root)

    exact_same_spelling = source.name == name
    case_only_same_entry = not exact_same_spelling and _is_case_only_same_entry(source, destination)

    lock_targets = [*footprint]
    if not exact_same_spelling and not case_only_same_entry:
        lock_targets.append(destination)

    with contextlib.ExitStack() as stack:
        try:
            for target in lock_targets:
                stack.enter_context(offline_file_access(target, what="rename"))
        except LiveConnectionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if exact_same_spelling:
            return source
        if case_only_same_entry:
            try:
                os.rename(source, destination)
            except OSError as exc:
                raise _map_rename_oserror(exc) from exc
            return destination
        if os.path.lexists(destination):
            raise HTTPException(status_code=409, detail="Path already exists")
        try:
            _rename_noreplace(source, destination)
        except OSError as exc:
            raise _map_rename_oserror(exc) from exc
    return destination
