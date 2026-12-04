"""Folders that ``/etc/fstab`` declares a filesystem for at boot and that have none mounted.

A disk that fails to mount (a ``nofail`` entry, a drive that dropped off the bus) leaves its
mount point an ordinary empty folder: everything written there lands on the disk underneath and
is hidden once the filesystem mounts. Like the kernel fault this is read on every call and never
cached: a filesystem mounts and unmounts while the process runs.
"""

from __future__ import annotations

import os
import re

_FSTAB = "/etc/fstab"
_MOUNTINFO = "/proc/self/mountinfo"
# Both files write a space, tab, newline or backslash inside a field as a three-digit octal escape.
_OCTAL_ESCAPE = re.compile(rb"\\([0-3][0-7]{2})")


def _path(field: bytes) -> str:
    """The path a mount-table field names, symlinks resolved: the kernel lists a mount under its
    resolved path, fstab may name it through a link."""
    return os.path.realpath(os.fsdecode(_OCTAL_ESCAPE.sub(lambda m: bytes([int(m.group(1), 8)]), field)))


def declared_mount_points(fstab: bytes, scope: str) -> list[str]:
    """The mount points at or inside *scope* that *fstab* asks to have mounted at boot.

    ``noauto`` entries are declared but not meant to be mounted, and ``none`` / ``swap`` are not
    folders. An ``x-systemd.automount`` entry stays: systemd holds an ``autofs`` mount on its
    mount point from boot on, so it is listed as mounted even before first use."""
    scope = os.path.realpath(scope)
    declared: list[str] = []
    for line in fstab.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[0].startswith(b"#") or not fields[1].startswith(b"/"):
            continue
        if b"noauto" in (fields[3].split(b",") if len(fields) > 3 else ()):
            continue
        path = _path(fields[1])
        if os.path.commonpath([scope, path]) == scope and path not in declared:
            declared.append(path)
    return declared


def absent_from(mountinfo: bytes, declared: list[str]) -> tuple[str, ...]:
    """The *declared* mount points that *mountinfo* (``/proc/<pid>/mountinfo`` text) does not list."""
    mounted = {_path(fields[4]) for line in mountinfo.splitlines() if len(fields := line.split()) > 4}
    return tuple(path for path in declared if path not in mounted)


def unmounted_declared_mounts(scope: str) -> tuple[str, ...]:
    """Mount points at or inside *scope* that ``/etc/fstab`` declares for mounting at boot and
    that are not mounted now. Empty off Linux and when either file is unreadable. A host whose
    fstab declares nothing in *scope* never opens the mount table."""
    try:
        with open(_FSTAB, "rb") as fstab:
            declared = declared_mount_points(fstab.read(), scope)
        if not declared:
            return ()
        with open(_MOUNTINFO, "rb") as mountinfo:
            return absent_from(mountinfo.read(), declared)
    except (OSError, ValueError):
        return ()
