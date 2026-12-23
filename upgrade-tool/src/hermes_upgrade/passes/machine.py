"""The sole host-input boundary for pass authors. Creating a Machine performs no installation I/O."""

import ctypes
import json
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
from functools import partial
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


def _expand_user(path: str) -> str | None:
    try:
        # Match os.path's spelling exactly; Path would normalize separators and dot components.
        expanded = os.path.expanduser(path)  # noqa: PTH111
    except (OSError, RuntimeError):
        return None
    return None if path.startswith('~') and expanded == path else expanded


def _absolute(value: object) -> Path | None:
    if isinstance(value, str) and value and (path := Path(value)).is_absolute():
        return path.resolve()
    return None  # never pin against the upgrade process's cwd


def _unknown_roots() -> tuple[Path, ...] | None:
    return None


def _unknown_install(path: str | Path) -> bool | None:
    return None


def _declared_tree(env: Callable[[str], str | None]) -> Path | None:
    root = _absolute(env('HERMES_INSTALL_ROOT'))
    if root is None:
        return None
    # A wrapper may name the steward root enclosing the package, not Hermes's code directory.
    return root if (root / 'hermes_constants.py').is_file() else None


def _json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


# Copied from hermes-agent v0.22.6 pm/environments.py:150-183; changes: return the proved store only.
def _payload_store(root: Path) -> Path | None:
    for folder in (root.parent, root):
        manifest = _json(folder / 'manifest.json')
        repo, store = manifest.get('repo'), manifest.get('store', '')
        runtime = manifest.get('runtime', {})
        commands = runtime.get('commands', {}) if isinstance(runtime, dict) else None
        if (isinstance(repo, str) and isinstance(store, str) and isinstance(commands, dict)
                and isinstance(commands.get('hermes', ''), str) and isinstance(manifest.get('venv', ''), str)
                and (folder / repo).resolve() == root):
            if not store:
                return None
            path = (folder / store).resolve()
            if not path.is_relative_to(folder):
                raise ValueError('payload store escapes its root')
            return path
    return None


def _configured_data_root(env: Callable[[str], str | None]) -> Path | None:
    # v0.22.6 hermes_constants.py:99-107,302-314. With an explicit absolute override,
    # recognize the ordinary custom-root/profile case. Do not guess an unstated root.
    raw = env('HERMES_HOME')
    path = _absolute(_expand_user(raw.strip())) if raw else None
    if path is not None and path.parent.name == 'profiles':
        return path.parent.parent
    return path


# Copied from hermes-agent v0.22.6 pm/environments.py:220-260 and pm/paths.py:66-71;
# changes: use the proved tree, no cwd or checkout guesses, return unknown for unproved owners.
def _pm_roots(env: Callable[[str], str | None]) -> tuple[Path, ...] | None:
    try:
        override = env('HERMES_RUNTIME_DIR')
        if override:
            store = _absolute(override)
        elif (root := _declared_tree(env)) is not None:
            store = _payload_store(root)
            if store is None:
                for folder in (root, *root.parents):
                    stamp = folder / 'install-stamp.json'
                    if stamp.is_file():
                        # An owning-home fallback can depend on a launcher and dependency facts.
                        store = _absolute(_json(stamp).get('runtimeDir'))
                        break
                else:
                    if data_root := _configured_data_root(env):
                        store = data_root / 'tools'
        else:
            return None
        if store is None:
            return None
        if not (store.parent / 'manifest.json').is_file():
            return (store,)
        data_root = _configured_data_root(env)
        return tuple(dict.fromkeys((store, (data_root / 'tools').resolve()))) if data_root else None
    except (OSError, RuntimeError, ValueError):
        return None


def _inside_install_tree(path: str | Path, env: Callable[[str], str | None]) -> bool | None:
    # v2026.9.21 hermes_constants.py:455,868-886. The caller passes the directory to test.
    try:
        root, candidate = _declared_tree(env), _absolute(str(path))
        return candidate.is_relative_to(root) if root is not None and candidate is not None else None
    except (OSError, RuntimeError, ValueError):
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
    # Account expansion is not cwd resolution. Relative input without a tilde stays relative.
    expand_user: Callable[[str], str | None] = _expand_user
    # Actual runtime and writable PM stores, deduplicated; None means the answer is not established.
    pm_store_roots: Callable[[], tuple[Path, ...] | None] = _unknown_roots
    # Is this directory inside the code tree? For a credential file, pass its original parent.
    inside_install_tree: Callable[[str | Path], bool | None] = _unknown_install
    # FACTS OUTSIDE THE HOME (owner decisions 2A and D3/D4 of 2026-12-16): properties of the
    # TARGET's start that the tool cannot observe. Stock defaults; a declaration replaces them.
    # A symbolic link on the launch path ABOVE the installation root (a linked /home): the root is
    # resolved before the tool sees it. 0.21.1-0.21.3 skip the home chmod under any link on the path.
    link_above_install_root: bool = False
    # The target's processes run elevated on Windows (UAC TokenElevation). Stock: a Desktop or CLI
    # start is not elevated. From 0.22.3 an elevated home initialization grants its own user.
    windows_elevated: bool = False
    # Desktop's resolved launch profile: "default" for the root or a live profile name.
    # Stock: unknown, not an assertion that Electron's userData preference is absent.
    # A CLI active_profile alone cannot override that preference.
    desktop_launch_profile: str | None = None
    # `--external-client-state NAME`: external client metadata the tool cannot read (a Desktop
    # renderer's connection configuration). Stock: absent. Names are lowercase tokens, for example
    # `desktop-launched.<profile>` for a profile a Desktop plugin's launcher runs (MACHINE-FACTS.md).
    external_client_state: tuple[str, ...] = ()

    def external_client(self, name: str) -> bool:
        return name in self.external_client_state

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
                pm_store_roots=partial(_pm_roots, _hermes_env),
                inside_install_tree=partial(_inside_install_tree, env=_hermes_env),
            )
