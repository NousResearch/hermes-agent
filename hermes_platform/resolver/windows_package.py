"""Where a Windows app package (MSIX) lives, and the app execution aliases that start it.

Windows runs files under ``WindowsApps`` only for processes that carry the package's identity: the
app itself and everything it starts. Task Scheduler and Explorer start a sign-in launcher without
that identity, so a launcher there must start the package through one of its app execution
aliases, which Windows activates inside the package (#154335).

Paths are Windows paths, handled with ``ntpath`` so the rules are the same on every host. The
caller passes the environment it means (``LOCALAPPDATA``, ``ProgramFiles``, ``ProgramW6432``).
"""

from __future__ import annotations

from collections.abc import Mapping
import ntpath
import os
import sys

# <Name>_<Version>_<Architecture>_<ResourceId>_<PublisherId>; only the resource id may be empty.
_FULL_NAME_FIELDS = 5


def _parts(path: str) -> list[str]:
    drive, rest = ntpath.splitdrive(ntpath.normpath(path))
    return [drive.casefold(), *(part.casefold() for part in rest.split("\\") if part)]


def _is_full_name(name: str) -> bool:
    fields = name.split("_")
    return len(fields) == _FULL_NAME_FIELDS and all(fields[index] for index in (0, 1, 2, 4))


def package_full_name(path: str, environ: Mapping[str, str]) -> str | None:
    """The package full name when ``path`` lies inside an installed package's folder, else ``None``.

    The folder is ``%ProgramFiles%\\WindowsApps\\<full name>`` (``ProgramW6432`` too, for a 32-bit
    caller), or ``<drive>:\\WindowsApps\\<full name>`` when Settings moved new apps to another drive.
    """
    parts = _parts(path)
    roots = [_parts(ntpath.join(environ[key], "WindowsApps"))
             for key in ("ProgramW6432", "ProgramFiles") if environ.get(key)]
    if len(parts) > 2 and parts[1] == "windowsapps" and parts[0]:
        roots.append(parts[:2])  # a moved volume: the drive's own top-level WindowsApps
    for root in roots:
        if len(parts) > len(root) + 1 and parts[:len(root)] == root:
            # The original spelling: the family name is matched case-insensitively, but shown as is.
            name = ntpath.normpath(path).split("\\")[len(root)]
            return name if _is_full_name(name) else None
    return None


def package_family_name(full_name: str) -> str:
    """``<Name>_<PublisherId>``: the first and last fields of the full name."""
    fields = full_name.split("_")
    return f"{fields[0]}_{fields[-1]}"


def app_execution_alias_candidates(alias: str, full_name: str, environ: Mapping[str, str]) -> list[str]:
    """Where Windows exposes ``<alias>.exe`` for this package, most specific first.

    The per-package folder (``WindowsApps\\<family name>\\``) holds only this package's aliases, so no
    other app can take that path; the bare one is shared by every package that declares the alias
    (see ``alias_starts_package``). Empty without ``LOCALAPPDATA``.
    """
    local = environ.get("LOCALAPPDATA", "").strip()
    if not local:
        return []
    folder = ntpath.join(local, "Microsoft", "WindowsApps")
    executable = f"{alias}.exe"
    return [
        ntpath.join(folder, package_family_name(full_name), executable),
        ntpath.join(folder, executable),  # shared: counted only when its link names the package
    ]


# The reparse tag of an app execution alias (winnt.h IO_REPARSE_TAG_APPEXECLINK).
APPEXECLINK_TAG = 0x8000001B


def _reparse_tag(path: str) -> int:
    """The reparse tag of the link at ``path`` itself, 0 for anything else (a test seam)."""
    try:
        return getattr(os.lstat(path), "st_reparse_tag", 0)
    except (OSError, ValueError):
        return 0


def alias_present(path: str) -> bool:
    """Whether ``path`` is an app execution alias: a link only the activation machinery follows, so
    an ordinary file someone put there is not one and would run without the package's identity."""
    return _reparse_tag(path) == APPEXECLINK_TAG


def _read_reparse_data(path: str) -> bytes | None:
    """The raw reparse buffer of the link at ``path``; ``None`` off Windows or when it cannot be read
    (a test seam)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                         wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                             wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                             wintypes.LPVOID]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        # FILE_READ_ATTRIBUTES, share all, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | BACKUP_SEMANTICS:
        # the link itself, never what it activates.
        handle = kernel32.CreateFileW(path, 0x80, 0x7, None, 3, 0x00200000 | 0x02000000, None)
        if handle in (None, wintypes.HANDLE(-1).value):
            return None
        try:
            buffer = ctypes.create_string_buffer(16 * 1024)
            returned = wintypes.DWORD()
            ok = kernel32.DeviceIoControl(handle, 0x000900A8, None, 0, buffer, len(buffer),  # FSCTL_GET_REPARSE_POINT
                                          ctypes.byref(returned), None)
            return buffer.raw[:returned.value] if ok else None
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError, TypeError):
        return None


def _link_package(data: bytes | None) -> str | None:
    """The package family an app execution link names: the first string of its version-3 string list.

    Layout: tag (4), data length (2), reserved (2), version (4), then NUL-terminated UTF-16 strings
    (package family, app user model id, target, app type). ``None`` for anything else.
    """
    if not data or len(data) < 12 or int.from_bytes(data[:4], "little") != APPEXECLINK_TAG:
        return None
    if int.from_bytes(data[8:12], "little") != 3:
        return None
    try:
        strings = data[12:].decode("utf-16-le").split("\0")
    except UnicodeDecodeError:
        return None
    if len(strings) < 2 or not strings[0]:
        return None
    return strings[0]


def alias_starts_package(path: str, family: str) -> bool:
    """Whether the alias at ``path`` starts ``family``'s package.

    The per-package folder ``WindowsApps\\<family>\\`` holds only that package's aliases. The shared
    folder holds one alias per name for whichever package claimed it (a Store build beside the
    direct-download one declares the same name), so there the link's own data must name ``family``;
    a link that cannot be read is not counted.
    """
    if ntpath.basename(ntpath.dirname(path)).casefold() == family.casefold():
        return True
    named = _link_package(_read_reparse_data(path))
    return named is not None and named.casefold() == family.casefold()
