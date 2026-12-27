"""Where a Windows app package (MSIX) lives, and the app execution aliases that start it.

Windows runs files under ``WindowsApps`` only for processes that carry the package's identity: the
app itself and everything it starts. Task Scheduler and Explorer start a sign-in launcher without
that identity, so a launcher there must start the package through one of its app execution
aliases, which Windows activates inside the package (#154335).

Paths are Windows paths, handled with ``ntpath`` so the rules are the same on every host. The
caller passes the environment it means (including the console's ``PATH`` and ``PATHEXT``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import ntpath
import os
import sys

# <Name>_<Version>_<Architecture>_<ResourceId>_<PublisherId>; only the resource id may be empty.
_FULL_NAME_FIELDS = 5


def _plain(path: str) -> str:
    """``path`` normalized without its ``\\\\?\\`` / ``\\\\.\\`` prefix (``\\\\?\\UNC\\`` names a share):
    the same file, spelled the way the package roots are."""
    path = path.replace("/", "\\")
    for prefix, plain in (("\\\\?\\unc\\", "\\\\"), ("\\\\?\\", ""), ("\\\\.\\", "")):
        if path[:len(prefix)].casefold() == prefix:
            path = plain + path[len(prefix):]
            break
    return ntpath.normpath(path)


def _realpath(path: str) -> str:
    """Where a junction or symlink in ``path`` leads (Windows only; elsewhere ``path``). A seam."""
    return _plain(os.path.realpath(path)) if sys.platform == "win32" else path


def _parts(path: str) -> list[str]:
    drive, rest = ntpath.splitdrive(path)
    return [drive.casefold(), *(part.casefold() for part in rest.split("\\") if part)]


def _is_full_name(name: str) -> bool:
    fields = name.split("_")
    return len(fields) == _FULL_NAME_FIELDS and all(fields[index] for index in (0, 1, 2, 4))


def _package_roots(parts: list[str], environ: Mapping[str, str]) -> list[list[str]]:
    folders = [_plain(ntpath.join(environ[key], "WindowsApps"))
               for key in ("ProgramW6432", "ProgramFiles") if environ.get(key)]
    roots = [_parts(folder) for folder in (*folders, *map(_realpath, folders))]
    if len(parts) > 2 and parts[1] == "windowsapps" and parts[0]:
        roots.append(parts[:2])  # a moved volume: the drive's own top-level WindowsApps
    return roots


def _member(path: str, environ: Mapping[str, str]) -> tuple[str, str, str] | None:
    parts = _parts(path)
    for root in _package_roots(parts, environ):
        if len(parts) > len(root) + 1 and parts[:len(root)] == root:
            # The original spelling: the family name is matched case-insensitively, but shown as is.
            drive, rest = ntpath.splitdrive(path)
            segments = [drive, *(part for part in rest.split("\\") if part)]
            name = segments[len(root)]
            if _is_full_name(name):
                return "\\".join(segments[:len(root)]), name, "\\".join(segments[len(root) + 1:])
    return None


def package_member(path: str, environ: Mapping[str, str]) -> tuple[str, str, str] | None:
    """``(WindowsApps root, package full name, package-relative member)`` for a path inside an
    installed package, else ``None``. Every spelling of one file gives the same answer (compare
    ``member`` with ``casefold``): any case, ``/`` or ``\\``, a ``\\\\?\\`` long-path prefix, and on
    Windows a junction or symlink to the folder.

    The folder is ``%ProgramFiles%\\WindowsApps\\<full name>`` (``ProgramW6432`` too, for a 32-bit
    caller), or ``<drive>:\\WindowsApps\\<full name>`` when Settings moved new apps to another drive.
    """
    plain = _plain(path)
    found = _member(plain, environ)
    if found is None and (real := _realpath(plain)) != plain:
        found = _member(real, environ)
    return found


def package_full_name(path: str, environ: Mapping[str, str]) -> str | None:
    """The package full name when ``path`` lies inside an installed package's folder, else ``None``."""
    location = package_member(path, environ)
    return location[1] if location is not None else None


def same_family_packages(full_name: str, entries: Iterable[str]) -> list[str]:
    """Installed package folders of the SAME family — name, architecture and publisher id — under
    one ``WindowsApps`` root, newest version first.

    A Store update replaces the versioned folder but keeps the family, so the newest sibling is
    the current package. ``entries`` is the root's listing; caller enumerates it.
    """
    fields = full_name.split("_")
    if not _is_full_name(full_name):
        return []
    wanted = (fields[0].casefold(), fields[2].casefold(), fields[4].casefold())
    candidates = []
    for entry in entries:
        candidate = str(entry).split("_")
        if not _is_full_name(str(entry)):
            continue
        if (candidate[0].casefold(), candidate[2].casefold(), candidate[4].casefold()) != wanted:
            continue
        candidates.append((_version_key(candidate[1]), str(entry)))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [entry for _key, entry in candidates]


def _version_key(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return ()


def package_family_name(full_name: str) -> str:
    """``<Name>_<PublisherId>``: the first and last fields of the full name."""
    fields = full_name.split("_")
    return f"{fields[0]}_{fields[-1]}"


def app_execution_alias(alias: str, full_name: str, environ: Mapping[str, str]) -> str | None:
    """Where Windows exposes ``<alias>.exe`` for this package: its per-package folder
    ``WindowsApps\\<family name>\\``, which holds only this package's aliases, so no other package can
    take that path. The shared ``WindowsApps\\<alias>.exe`` is never used: whichever package claims
    the name last owns it, and a launcher written for this package would then start that one.
    ``None`` without ``LOCALAPPDATA``.
    """
    local = environ.get("LOCALAPPDATA", "").strip()
    if not local:
        return None
    return ntpath.join(local, "Microsoft", "WindowsApps", package_family_name(full_name), f"{alias}.exe")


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


def _alias_payload(path: str) -> bytes | None:
    """Read the link itself, without starting a command or parsing the private AppExecLink format."""
    if sys.platform != "win32":
        return None
    import _winapi
    import ctypes
    from ctypes import wintypes

    open_reparse_point = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
    get_reparse_point = 0x000900A8  # FSCTL_GET_REPARSE_POINT
    share_all = 0x7  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    data = ctypes.create_string_buffer(16 * 1024)  # MAXIMUM_REPARSE_DATA_BUFFER_SIZE
    size = wintypes.DWORD()
    try:
        handle = _winapi.CreateFile(path, 0, share_all, 0, _winapi.OPEN_EXISTING, open_reparse_point, 0)
        try:
            ok = ctypes.WinDLL("kernel32").DeviceIoControl(
                wintypes.HANDLE(handle), get_reparse_point, None, 0, data, len(data), ctypes.byref(size), None,
            )
        finally:
            _winapi.CloseHandle(handle)
    except OSError:
        return None
    if not ok or size.value <= 8 or int.from_bytes(data.raw[:4], "little") != APPEXECLINK_TAG:
        return None
    return data.raw[:size.value]


def _same_alias(private: str, public: str) -> bool:
    # Windows copies the package's reparse data to the enabled shared alias. Its
    # name and reparse tag alone cannot identify the package that currently owns it.
    if not alias_present(public):
        return False
    payload = _alias_payload(private)
    return bool(payload) and payload == _alias_payload(public)


def alias_replaces_command(
    shim: str, alias: str, environ: Mapping[str, str], *, also_removing: tuple[str, ...] = (),
) -> bool:
    """Will a shell find this package's alias after removing the verified source launchers?"""
    stem = ntpath.splitext(ntpath.basename(shim))[0]
    extensions = {ext.lower() for ext in environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";") if ext}
    if ".exe" not in extensions or ntpath.basename(alias).lower() != f"{stem}.exe".lower():
        return False
    private = ntpath.dirname(alias)
    shared = ntpath.dirname(private)
    public = ntpath.join(shared, ntpath.basename(alias))
    expected = {ntpath.normcase(ntpath.normpath(path)) for path in (alias, public, shim, *also_removing)}
    # PowerShell also considers scripts. Never skip the entire source bin directory:
    # a different command there can still shadow the package after the switch.
    extensions.add(".ps1")
    for entry in environ.get("PATH", "").split(";"):
        if not entry:
            continue
        directory = ntpath.normpath(entry.strip('"'))
        if not ntpath.isabs(directory):
            return False
        candidates = (ntpath.join(directory, stem + ext) for ext in extensions)
        if any(ntpath.lexists(path) for path in candidates if ntpath.normcase(path) not in expected):
            return False
        if ntpath.normcase(directory) == ntpath.normcase(private):
            return alias_present(alias)
        if ntpath.normcase(directory) == ntpath.normcase(shared):
            return _same_alias(alias, public)
    return False
