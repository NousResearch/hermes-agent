"""Conservative Win32 admission for the local backend's edits: reads, writes and verification."""

import ctypes
import ntpath
import os
import re
import stat
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from terminal_backends.environment import env_uses_host_filesystem
from terminal_backends.local import LocalEnvironment, _bash_safe_path, _cwd_usable, _find_bash, _make_run_env, _msys_to_windows_path


@dataclass
class _Edit:
    env: LocalEnvironment
    equivalent: dict[tuple[str, str], bool] = field(default_factory=dict)


_edit: ContextVar[_Edit | None] = ContextVar("windows_file_edit", default=None)


@contextmanager
def edit_scope(env: object, enabled: bool):
    # Never bypass a sandbox or plugin backend, including LocalEnvironment subclasses.
    if sys.platform != "win32" or not enabled or type(env) is not LocalEnvironment or not env_uses_host_filesystem(env):
        yield
        return
    current = _edit.get()
    if current is not None and current.env is env:  # a patch's own write: keep its Bash mapping
        yield
        return
    token = _edit.set(_Edit(env))
    try:
        yield
    finally:
        _edit.reset(token)


def _drive_path(path: str) -> Path | None:
    drive, tail = ntpath.splitdrive(path.replace("\\", "/"))
    if not re.fullmatch(r"[a-zA-Z]:", drive) or not tail.startswith("/"):
        return None
    # Don't let Path normalize away components that Git Bash may interpret differently.
    is_reserved = getattr(ntpath, "isreserved", None)
    if is_reserved is None or is_reserved(tail) or any(p in ("", ".", "..") for p in tail[1:].split("/")):
        return None
    return Path(path)


def _fixed_volume(path: Path) -> bool:
    kernel = ctypes.windll.kernel32
    target = ctypes.create_unicode_buffer(1024)
    return (kernel.GetDriveTypeW(path.anchor) == 3  # DRIVE_FIXED
            and bool(kernel.QueryDosDeviceW(path.drive, target, len(target)))
            and re.fullmatch(r"\\Device\\HarddiskVolume\d+", target.value) is not None)


def _plain_chain(path: Path, *, directory: bool) -> bool:
    # Walk root first: a junction could silently take even lstat onto a remote volume.
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        blocked = stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_OFFLINE
        if not stat.S_ISDIR(info.st_mode):
            # MSYS emulated links can be SYSTEM files or READONLY shortcuts, never directories
            # (C:\Users itself is READONLY). Check both on every lookup: a shortcut can replace
            # a previously admitted file.
            blocked |= stat.FILE_ATTRIBUTE_SYSTEM | stat.FILE_ATTRIBUTE_READONLY
        mode_ok = stat.S_ISREG(info.st_mode) if part == path and not directory else stat.S_ISDIR(info.st_mode)
        if not mode_ok or info.st_file_attributes & blocked:
            return False
    return True


def _same_bash_paths(env: LocalEnvironment, cwd: Path, target: Path) -> bool:
    # Ask the resolver's own MSYS runtime about the exact spellings used by the shell.
    # A drive-letter round trip alone can't see an fstab remap or text-mode mount.
    bash = Path(_find_bash())
    git_root = bash.parent.parent
    if git_root.name.lower() == "usr":
        git_root = git_root.parent
    cygpath = git_root / "usr" / "bin" / "cygpath.exe"
    shell_cwd, shell_target = map(_bash_safe_path, (str(cwd), str(target)))
    env_vars = _make_run_env(env.env)
    env_vars["LC_ALL"] = "C.UTF-8"
    result = subprocess.run(
        [str(cygpath), "-of", "-"], cwd=cwd, env=env_vars,
        input=f"-w {shell_cwd}\n-w {shell_target}\n-M {shell_target}\n".encode(),
        capture_output=True, timeout=10, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return result.stdout.decode("utf-8").splitlines() == [str(cwd), str(target), f"{shell_target}: binary"]


def display_readable(path: str) -> bool:
    """A resolved drive path that names the same ordinary file for Windows and for Git Bash."""
    if not re.match(r"^[A-Za-z]:[\\/]", path) or not _same_file_in_bash(path):
        return False
    if sys.version_info >= (3, 13):
        return not ntpath.isreserved(path)
    return ":" not in path[2:] and not Path(path).is_reserved()


def _same_file_in_bash(path: str) -> bool:
    """False when Git Bash may open something else under this name: a missing ``name`` can be its
    ``name.lnk`` / ``name.exe``, and a SYSTEM file or a shortcut can be one of its emulated links."""
    try:
        attributes = os.stat(path).st_file_attributes
    except (OSError, ValueError):
        return False
    return not attributes & stat.FILE_ATTRIBUTE_SYSTEM and not path.lower().endswith(".lnk")


def _absent(path: Path) -> bool:
    # MSYS resolves a missing ``name`` to ``name.lnk`` (an emulated symlink) or ``name.exe``.
    return not any(map(os.path.lexists, (str(path), f"{path}.lnk", f"{path}.exe")))


def regular_path(env: object, cwd: str, path: str) -> str | None:
    """An existing plain file with the same binary namespace, or use the shell."""
    return _admitted(env, cwd, path, new=False)


def new_path(env: object, cwd: str, path: str) -> str | None:
    """A name nothing answers to yet, in an existing plain directory, or use the shell."""
    return _admitted(env, cwd, path, new=True)


def _admitted(env: object, cwd: str, path: str, *, new: bool) -> str | None:
    edit = _edit.get()
    if edit is None or env is not edit.env:
        return None
    target = _drive_path(path)
    # The wrapper accepts /c/... as-is. Other POSIX spellings are not aliases we can assume.
    current = _drive_path(_msys_to_windows_path(cwd) if re.match(r"^/[a-z]/", cwd) else cwd)
    if target is None or current is None:
        return None
    key = str(current), str(target)
    if edit.equivalent.get(key) is False:
        return None
    try:
        if new and not _absent(target):
            return None
        checked = target.parent if new else target
        if not (_fixed_volume(target) and _plain_chain(checked, directory=new)
                and _fixed_volume(current) and _plain_chain(current, directory=True) and _cwd_usable(str(current))):
            return None
        # Recheck the live path chain above even when reusing the Bash mapping.
        if key not in edit.equivalent:
            edit.equivalent[key] = _same_bash_paths(edit.env, current, target)
        return key[1] if edit.equivalent[key] else None
    except FileNotFoundError:
        return None  # not there (yet): says nothing about how Bash maps the name
    except (OSError, RuntimeError, subprocess.SubprocessError, UnicodeError):
        edit.equivalent[key] = False
        return None
