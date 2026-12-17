"""Workspace change events: ``on_cwd_changed`` when a session's workspace root moves, and opt-in
``on_file_changed`` for files under that root matching ``hooks_watch.files`` globs.

Metadata only (root, relative path, change kind), never file contents. One stdlib polling watcher per
session, re-rooted on every cwd transition and stopped when the session closes. Globs are confined to the
root: absolute or ``..`` patterns are ignored and a match whose real path leaves the root (a symlink
escape) is never reported. Changes coalesce per path over ``debounce_ms`` so an editor's atomic
rename save is one ``modified`` event; a file a hook rewrites in response to its own event never triggers
it again.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

POLL_SECONDS = 0.25
DEFAULT_DEBOUNCE_MS = 300
_MAX_FILES = 5000  # per session root; a glob matching more is truncated (logged once)

_lock = threading.Lock()
_roots: dict[str, str] = {}
_watches: dict[str, _RootWatch] = {}

Snapshot = dict[str, tuple[int, int, int]]


def _watch_config() -> tuple[list[str], float]:
    """``(globs, debounce seconds)`` from the active profile's ``hooks_watch`` config (empty = off)."""
    try:
        from hermes_cli.config import load_config_readonly
        raw = load_config_readonly().get("hooks_watch") or {}
    except Exception:
        logger.debug("hooks_watch config unreadable", exc_info=True)
        return [], DEFAULT_DEBOUNCE_MS / 1000
    if not isinstance(raw, dict):
        return [], DEFAULT_DEBOUNCE_MS / 1000
    globs = [g.strip() for g in raw.get("files") or [] if isinstance(g, str) and g.strip()]
    confined = [g for g in globs if not os.path.isabs(g) and ".." not in Path(g).parts]
    try:
        debounce_ms = max(0, int(raw.get("debounce_ms", DEFAULT_DEBOUNCE_MS)))
    except (TypeError, ValueError):
        debounce_ms = DEFAULT_DEBOUNCE_MS
    return confined, debounce_ms / 1000


def _scan(root: Path, globs: list[str]) -> Snapshot:
    """``{relative posix path: (inode, mtime_ns, size)}`` for regular files under ``root`` matching ``globs``."""
    out: Snapshot = {}
    try:
        real_root = root.resolve(strict=True)
    except OSError:
        return out
    for pattern in globs:
        try:
            matches = list(root.glob(pattern))
        except (OSError, ValueError):
            continue
        for path in matches:
            if len(out) >= _MAX_FILES:
                return out
            try:
                real = path.resolve(strict=True)
                if not real.is_relative_to(real_root) or not real.is_file():
                    continue  # symlink escape or not a file
                st = real.stat()
            except OSError:
                continue
            out[path.relative_to(root).as_posix()] = (st.st_ino, st.st_mtime_ns, st.st_size)
    return out


def _merge(pending: dict[str, str], rel: str, change: str) -> None:
    """Coalesce one path's changes inside a debounce window into the net effect."""
    prior = pending.get(rel)
    if prior == "created" and change == "deleted":
        del pending[rel]  # transient file (an editor's temp) never existed as far as hooks see
    elif prior == "created":
        pending[rel] = "created"
    elif prior == "deleted" and change == "created":
        pending[rel] = "modified"  # replaced in place (delete + recreate)
    else:
        pending[rel] = change


class _RootWatch:
    def __init__(self, session_id: str, root: Path, globs: list[str], debounce: float) -> None:
        self.session_id, self.root, self.globs, self.debounce = session_id, root, globs, debounce
        # Bound at creation: the watcher thread dispatches under the opening session's profile scope.
        self._ctx = contextvars.copy_context()
        self._stop = threading.Event()
        self._snapshot = _scan(root, globs)
        self._thread = threading.Thread(target=self._run, name=f"workspace-watch-{session_id[:12]}", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        pending: dict[str, str] = {}
        last_change = 0.0
        while not self._stop.wait(POLL_SECONDS):
            current = _scan(self.root, self.globs)
            if current != self._snapshot:
                for rel in self._snapshot.keys() - current.keys():
                    _merge(pending, rel, "deleted")
                for rel, sig in current.items():
                    before = self._snapshot.get(rel)
                    if before is None:
                        _merge(pending, rel, "created")
                    elif before != sig:
                        _merge(pending, rel, "modified")
                self._snapshot = current
                last_change = time.monotonic()
            elif pending and time.monotonic() - last_change >= self.debounce:
                self._emit(pending)
                # Loop suppression: a hook rewriting the file it was told about is the new baseline for that
                # file; any other file changed meanwhile keeps its old baseline and is reported next poll.
                after = _scan(self.root, self.globs)
                self._snapshot = {rel: sig for rel, sig in self._snapshot.items() if rel not in pending}
                self._snapshot.update({rel: after[rel] for rel in pending if rel in after})
                pending = {}

    def _emit(self, pending: dict[str, str]) -> None:
        from hermes_cli.plugins import invoke_hook
        for rel, change in sorted(pending.items()):
            if self._stop.is_set():
                return  # session closed or re-rooted mid-batch
            try:
                self._ctx.run(invoke_hook, "on_file_changed", session_id=self.session_id,
                              root=str(self.root), path=rel, change=change)
            except Exception:
                logger.debug("on_file_changed dispatch failed", exc_info=True)


def observe_session_cwd(session_id: str, cwd: Optional[str]) -> None:
    """Record ``session_id``'s workspace root. A change from a known root fires ``on_cwd_changed`` once and
    re-roots the file watcher; the first observation is the baseline. Call under the session's profile scope."""
    if not session_id or not cwd:
        return
    try:
        root = Path(cwd).expanduser().resolve()
    except OSError:
        return
    new = str(root)
    globs, debounce = _watch_config()
    with _lock:
        old = _roots.get(session_id)
        if old == new and (session_id in _watches or not globs):
            return  # same root, watcher already matches config (once per turn: keep it cheap)
        _roots[session_id] = new
        stale = _watches.pop(session_id, None)
        if globs and root.is_dir():
            _watches[session_id] = _RootWatch(session_id, root, globs, debounce)
    if stale is not None:
        stale.close()
    if old is not None and old != new:
        from hermes_cli.plugins import invoke_hook
        try:
            invoke_hook("on_cwd_changed", session_id=session_id, old_cwd=old, new_cwd=new)
        except Exception:
            logger.debug("on_cwd_changed dispatch failed", exc_info=True)


def close_session(session_id: Optional[str]) -> None:
    """Stop ``session_id``'s watcher and forget its root; nothing fires for it afterwards."""
    if not session_id:
        return
    with _lock:
        _roots.pop(session_id, None)
        watch = _watches.pop(session_id, None)
    if watch is not None:
        watch.close()


def reset_for_tests() -> None:
    with _lock:
        watches = list(_watches.values())
        _watches.clear()
        _roots.clear()
    for watch in watches:
        watch.close()
