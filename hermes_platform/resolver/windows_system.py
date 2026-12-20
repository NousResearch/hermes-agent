"""Absolute paths for the Windows tools that ship in the system directory.

``CreateProcess`` resolves a bare ``whoami.exe`` through the application directory, the parent's
current directory and only then the system directory, so a same-named program reachable first
(Git for Windows' GNU coreutils ``usr\\bin\\whoami.exe``, a copy planted in the repo Hermes works
in) runs with other semantics. Spawning the absolute path never searches. The system directory
comes from ``GetSystemDirectoryW``, never from ``%SystemRoot%``, which the process environment
can carry stale or missing.
"""

from __future__ import annotations

import functools
import ntpath
import os


# Tools below the system directory's top level, relative to it. Every other name is ``<name>.exe``.
_SUBPATHS = {
    "powershell": ("WindowsPowerShell", "v1.0", "powershell.exe"),
    "wmic": ("wbem", "WMIC.exe"),
}


@functools.cache
def _system_directory() -> str:
    import ctypes

    buf = ctypes.create_unicode_buffer(260)
    length = ctypes.WinDLL("kernel32", use_last_error=True).GetSystemDirectoryW(buf, len(buf))
    if not 0 < length < len(buf):
        raise ctypes.WinError(ctypes.get_last_error())
    return buf.value


def system_tool(name: str) -> str:
    """``name`` as the absolute path of the copy in the Windows system directory.

    Off Windows the name comes back unchanged (POSIX ``exec`` never searches the cwd). The path is
    returned whether or not the file exists: a missing tool fails the spawn with
    ``FileNotFoundError``, exactly as the bare name would, and never falls back to a search.
    """
    if os.name != "nt":  # the host itself, like core._known_dir_variants: kernel32 is only here
        return name
    stem = name.lower().removesuffix(".exe")
    return ntpath.join(_system_directory(), *_SUBPATHS.get(stem, (f"{stem}.exe",)))


def vbs_runtime_available() -> bool:
    """Whether legacy ``.vbs`` launchers can run via Windows Script Host on this host.

    Uses ``GetSystemDirectoryW`` (never ``%SystemRoot%``) to confirm ``vbscript.dll`` and
    ``wscript.exe`` exist, and checks the HKLM/HKCU Windows Script Host ``Enabled`` policy.
    Always returns True off Windows (the host has no WSH runtime).
    """
    if os.name != "nt":
        return True
    try:
        sysdir = _system_directory()
    except OSError:
        return False
    if not os.path.isfile(ntpath.join(sysdir, "vbscript.dll")):
        return False
    if not os.path.isfile(ntpath.join(sysdir, "wscript.exe")):
        return False
    import winreg

    subkey = r"Software\Microsoft\Windows Script Host\Settings"
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, "Enabled")
                if value in (0, "0"):
                    return False
        except OSError:
            continue
    return True
