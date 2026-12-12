"""The sole host-input boundary for pass authors. Creating a Machine performs no installation I/O."""

import ctypes
import os
import re
import socket
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import Platform


def _sid() -> str:
    """Use the process token, never environment-provided account names."""
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    token = w.HANDLE()
    if not security.OpenProcessToken(w.HANDLE(-1), 8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = w.DWORD()
        security.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        data = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, 1, data, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        text = w.LPWSTR()
        if not security.ConvertSidToStringSidW(ctypes.c_void_p.from_buffer(data), ctypes.byref(text)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return text.value
        finally:
            kernel.LocalFree(text)
    finally:
        kernel.CloseHandle(token)


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:193-218; changes: snapshot the mount table.
def _mounts() -> Callable[[str], str]:
    mounts = {}
    if sys.platform == "linux":
        try:
            lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        for line in lines:
            fields, _, tail = line.partition(" - ")
            parts = fields.split()
            if len(parts) >= 5 and tail.split():
                point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), parts[4])
                mounts.setdefault(point, tail.split()[0].lower())
    ordered = sorted(mounts, key=len, reverse=True)

    def lookup(path: str) -> str:
        return next((mounts[p] for p in ordered if p == path or path.startswith(p.rstrip("/") + "/")), "")

    return lookup


def _zone() -> tzinfo:
    if os.name == "posix":
        try:
            with Path("/etc/localtime").open("rb") as stream:
                return ZoneInfo.from_file(stream)
        except OSError, ValueError:
            pass
    return datetime.now(UTC).astimezone().tzinfo or UTC


def _umask() -> int:
    # The only portable read is set-and-restore; the tool is single-threaded when it asks.
    current = os.umask(0o077)
    os.umask(current)
    return current


def _no_pause(seconds: float) -> None:
    return None


# Host files outside the installation that a release reads when it decides HOW to write (its
# container test before a chmod). Named here so that no pass carries a host path.
HOST_FILES = {
    "docker-marker": "/.dockerenv",
    "podman-marker": "/run/.containerenv",
    "init-cgroup": "/proc/1/cgroup",
    "self-mountinfo": "/proc/self/mountinfo",
    "kernel-version": "/proc/version",
}
# Besides its own `HERMES_*` switches, the one foreign variable a release's container test reads.
ENV_NAMES = frozenset({"KUBERNETES_SERVICE_HOST"})


def _allowed(name: str) -> None:
    if not name.startswith("HERMES_") and name not in ENV_NAMES:
        raise ValueError(f"not a switch a release consults: {name}")


def _host_file(name: str) -> bytes | None:
    try:
        return Path(HOST_FILES[name]).read_bytes()
    except OSError:
        return None


def _hermes_env(name: str) -> str | None:
    _allowed(name)
    return os.environ.get(name)


def _no_env(name: str) -> str | None:
    _allowed(name)
    return None


# The administrator's managed scope: values that win over the user's per leaf key. The release
# strips pinned leaves when it saves the user's config and refuses to edit pinned `.env` names, so
# its content is an input of those writes. Read-only; its `.env` may hold secrets: use the names
# only, never copy, log or report a value.
MANAGED_FILES = frozenset({"config.yaml", ".env"})
_MANAGED_DEFAULT = "/etc/hermes"


def _managed_file(name: str) -> bytes | None:
    if name not in MANAGED_FILES:
        raise ValueError(f"not a managed-scope file: {name}")
    # Copied from hermes-agent v2026.8.31 hermes_cli/managed_scope.py:52-71; changes: returns bytes.
    override = (os.environ.get("HERMES_MANAGED_DIR") or "").strip()
    root = Path(override) if override else Path(_MANAGED_DEFAULT)
    if not root.is_dir():
        return None
    try:
        return (root / name).read_bytes()
    except OSError:
        return None


def _no_managed_file(name: str) -> bytes | None:
    if name not in MANAGED_FILES:
        raise ValueError(f"not a managed-scope file: {name}")
    return None


def _no_host_file(name: str) -> bytes | None:
    HOST_FILES[name]
    return None


@dataclass(frozen=True, slots=True)
class Machine:
    """Host observations plus injectable generators. Family is the sys.platform spelling."""

    family: str
    platform: Platform
    now: Callable[[], datetime]
    local_zone: tzinfo
    new_uuid_hex: Callable[[], str]
    user_id: int | str
    hostname: str
    mount_type: Callable[[str], str]
    sqlite_version: tuple[int, ...]
    fts5: bool
    trigram: bool

    pid: int = 0
    # Permission bits the process withholds from a file it creates. A store or file the release
    # creates without setting a mode gets `0o666 & ~umask`; publish that with `home.chmod`.
    umask: int = 0o022
    # The release's own waits between retries of a transient error. The default does not wait.
    pause: Callable[[float], None] = _no_pause
    # Hermes's own `HERMES_*` switches (and the `ENV_NAMES`) as set for the tool, only where the
    # release consults one while it converts or writes (its chmod opt-outs, managed mode, its
    # container test). Never a path or a secret.
    hermes_env: Callable[[str], str | None] = _no_env
    # Content of a HOST_FILES entry, `None` when absent or unreadable.
    host_file: Callable[[str], bytes | None] = _no_host_file
    # What a NAIVE local wall time means as an epoch for a process started here: the release's
    # `naive.timestamp()`, which follows the C library (the TZ variable when set, else the system
    # zone) through gaps and folds. `None` derives it from `local_zone`.
    naive_timestamp: Callable[[datetime], float] | None = None
    # A file of the administrator's managed scope (`MANAGED_FILES`), `None` when there is no scope
    # or no such file. Check per target whether the release has the scope at all.
    managed_file: Callable[[str], bytes | None] = _no_managed_file

    def created_mode(self, requested: int = 0o666) -> int:
        """Mode of a file the release creates with ``requested`` bits and no later chmod."""
        return requested & ~self.umask

    def local_timestamp(self, naive: datetime) -> float:
        """Epoch of a naive local wall time, as the release's own process would compute it."""
        if naive.tzinfo is not None:
            raise ValueError("local_timestamp takes a naive datetime")
        if self.naive_timestamp is not None:
            return self.naive_timestamp(naive)
        return naive.replace(tzinfo=self.local_zone).timestamp()

    def new_uuid(self) -> str:
        return str(UUID(hex=self.new_uuid_hex()))

    @classmethod
    def current(cls) -> Machine:
        with closing(sqlite3.connect(":memory:")) as probe:
            return cls(
                sys.platform,
                Platform.current(),
                lambda: datetime.now(UTC),
                _zone(),
                lambda: uuid4().hex,
                _sid() if os.name == "nt" else os.getuid(),
                socket.gethostname(),
                _mounts(),
                sqlite3.sqlite_version_info,
                sqlitex.fts5_available(probe),
                sqlitex.trigram_available(probe),
                os.getpid(),
                _umask(),
                time.sleep,
                _hermes_env,
                _host_file,
                datetime.timestamp,
                _managed_file,
            )
