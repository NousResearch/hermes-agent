"""Effect traps for config-observer windows (test helper, not a sandbox).

:class:`EffectTrap` records, while active, every application effect the observer contract
forbids: filesystem mutation (audit events for write-mode opens, mkdir, rename, remove, chmod,
utime, ...), any logger call (enabled or not), warning attempts (even filtered or caught),
thread starts, network attempts (connect,
getaddrinfo) and calls into the remote plane credential resolver. It records instead of raising,
so an effect inside a ``try/except`` is still caught. :func:`tree_fingerprint` hashes a directory
tree (paths, bytes, mode, mtime) for before/after comparisons.

The audit hook is installed once per process and is inert while no trap is active. It is a
Python audit hook: native code that bypasses CPython's I/O is not covered.
"""
from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest import mock

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_FS_EVENTS = frozenset({
    "os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.chmod", "os.chown", "os.utime",
    "os.truncate", "os.symlink", "os.link", "shutil.copyfile", "shutil.copymode", "shutil.copystat",
    "shutil.copytree", "shutil.move", "shutil.rmtree", "tempfile.mkstemp", "tempfile.mkdtemp",
})
_THREAD_EVENTS = frozenset({"_thread.start_new_thread", "_thread.start_joinable_thread"})
_NET_EVENTS = frozenset({"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"})
_LOG_METHODS = ("debug", "info", "warning", "warn", "error", "exception", "critical", "fatal", "log")

_ACTIVE: list[EffectTrap] = []
_HOOKED = False


def _is_write_open(args: tuple) -> bool:
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 else 0
    if isinstance(mode, str) and any(c in mode for c in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _hook(event: str, args: tuple) -> None:
    if not _ACTIVE:
        return
    if (event == "open" and args and not isinstance(args[0], int) and _is_write_open(args)) or event in _FS_EVENTS:
        kind = "write"
    elif event in _THREAD_EVENTS:
        kind = "thread"
    elif event in _NET_EVENTS:
        kind = "network"
    else:
        return
    for trap in tuple(_ACTIVE):
        trap.record(kind, event, args[0] if args else None)


def _install_hook() -> None:
    global _HOOKED
    if not _HOOKED:
        sys.addaudithook(_hook)
        _HOOKED = True


class EffectTrap:
    """``with EffectTrap() as trap: ...`` then ``trap.events`` / ``trap.kinds()``."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, str]] = []
        self._lock = threading.Lock()
        self._stack = ExitStack()

    def record(self, kind: str, event: str, target: Any) -> None:
        with self._lock:
            self.events.append((kind, event, repr(target)[:200]))

    def kinds(self) -> set[str]:
        return {kind for kind, _, _ in self.events}

    def __enter__(self) -> EffectTrap:
        _install_hook()
        for name in _LOG_METHODS:
            original = getattr(logging.Logger, name)
            self._stack.enter_context(mock.patch.object(logging.Logger, name, self._logged(name, original)))
        self._patch_auth()
        for name in ("warn", "warn_explicit"):
            original = getattr(warnings, name)
            self._stack.enter_context(mock.patch.object(warnings, name, self._warned(name, original)))
        _ACTIVE.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        _ACTIVE.remove(self)
        self._stack.close()

    def _warned(self, name: str, original):
        def wrapper(*args, **kwargs):
            # Record the attempt even when filtered out or raised and caught. Do not retain
            # the warning message (it can contain a private document). Test-only instrumentation.
            self.record("warning", name, None)
            return original(*args, **kwargs)

        return wrapper

    def _logged(self, name: str, original):
        trap = self

        def wrapper(logger_self, *args, **kwargs):
            trap.record("logger", name, getattr(logger_self, "name", "?"))
            return original(logger_self, *args, **kwargs)

        return wrapper

    def _patch_auth(self) -> None:
        """Wrap the remote plane credential entry points when that plugin is importable."""
        try:
            from plugins.config_backends.remote import client, credentials
        except ImportError:
            return
        for module, name in ((client, "bearer"), (client, "plane_token"), (credentials, "plane_token")):
            original = getattr(module, name, None)
            if original is None:
                continue
            self._stack.enter_context(mock.patch.object(module, name, self._auth(name, original)))

    def _auth(self, name: str, original):
        trap = self

        def wrapper(*args, **kwargs):
            trap.record("auth", name, None)
            return original(*args, **kwargs)

        return wrapper


def tree_fingerprint(*roots: Path) -> str:
    """Digest of every path under *roots*: relative path, kind, mode, size, mtime_ns and bytes."""
    digest = hashlib.sha256()
    for root in roots:
        root = Path(root)
        if not root.exists():
            digest.update(f"absent:{root}\n".encode())
            continue
        for path in sorted([root, *root.rglob("*")]):
            st = path.lstat()
            digest.update(f"{path.relative_to(root)}|{st.st_mode}|{st.st_size}|{st.st_mtime_ns}\n".encode())
            if path.is_file() and not path.is_symlink():
                digest.update(path.read_bytes())
    return digest.hexdigest()
