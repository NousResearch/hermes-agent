"""Atomic commit-vs-cancel handshake between ``hermes update`` and ``POST /api/hermes/update/cancel``.

Both sides race on a single per-action gate file (``<root>/logs/.update-gate-<action_id>``)
published from an already-populated sibling temp file via atomic non-replacing ``os.link``
(with an atomic lock-directory + ``os.replace`` fallback on volumes that disallow hard links,
such as exFAT), so the gate file never appears empty and never overwrites an existing winner:

- The dashboard cancel handler calls :func:`request_cancel` to claim ``"cancel"``.
  If the updater already claimed ``"committed"``, cancellation is refused (HTTP 409)
  and the updater process is never signalled.
- The updater checks :func:`is_cancel_requested` during gateway drain waits and
  calls :func:`claim_commit` inside ``arm_commit_point`` right before modifying the
  checkout. If ``"cancel"`` already won, the updater rolls back any paused gateways
  itself and exits cleanly before touching files.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_default_hermes_root, get_hermes_home

_ACTION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_CANCEL = "cancel"
_COMMITTED = "committed"


class CancelGateError(OSError):
    """Raised when a dashboard action's cancel/commit gate cannot be persisted."""


def _resolve_action_id(action_id: Optional[str]) -> Optional[str]:
    raw = (action_id if action_id is not None else os.environ.get("HERMES_ACTION_ID", "")).strip()
    if not raw or not _ACTION_ID_RE.fullmatch(raw):
        return None
    return raw


def _gate_base(log_dir: Optional[Path] = None) -> Path:
    return log_dir if log_dir is not None else (get_default_hermes_root(home=get_hermes_home()) / "logs")


def gate_path(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> Optional[Path]:
    """Return the per-action gate file path, or ``None`` when no valid action id is present."""
    aid = _resolve_action_id(action_id)
    if not aid:
        return None
    return _gate_base(log_dir) / f".update-gate-{aid}"


def targets_path(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> Optional[Path]:
    """Return the per-action paused-gateway targets file path, or ``None`` without an action id."""
    aid = _resolve_action_id(action_id)
    if not aid:
        return None
    return _gate_base(log_dir) / f".update-targets-{aid}.json"


def record_pause_targets(
    targets: list[dict[str, Any]],
    action_id: Optional[str] = None,
    *,
    log_dir: Optional[Path] = None,
) -> None:
    """Persist the exact gateway ``(home, pid)`` identities this updater run asked to pause."""
    path = targets_path(action_id, log_dir=log_dir)
    if path is None:
        return
    clean = [
        {"home": str(t["home"]), "pid": int(t["pid"])}
        for t in targets
        if isinstance(t, dict) and t.get("home") and isinstance(t.get("pid"), int)
    ]
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(clean), encoding="utf-8")
        os.replace(tmp, path)


def read_pause_targets(
    action_id: Optional[str] = None,
    *,
    log_dir: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Return the gateway ``(home, pid)`` targets recorded by *action_id*'s updater, or ``[]``."""
    path = targets_path(action_id, log_dir=log_dir)
    if path is None:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [
        {"home": str(t["home"]), "pid": int(t["pid"])}
        for t in data
        if isinstance(t, dict) and t.get("home") and isinstance(t.get("pid"), int)
    ]


def read_gate_state(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> Optional[str]:
    """Return ``"cancel"``, ``"committed"``, or ``None`` if neither side has claimed the gate."""
    path = gate_path(action_id, log_dir=log_dir)
    if path is None:
        return None
    try:
        state = path.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    return state if state in (_CANCEL, _COMMITTED) else None


_NO_HARDLINK_ERRNOS = frozenset(
    code
    for code in (
        errno.EPERM,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EXDEV,
        getattr(errno, "ENOTSUP", None),
    )
    if code is not None
)


def _publish_via_lock_dir(tmp: Path, path: Path) -> bool:
    """Atomic no-replace publish for writable filesystems without hard-link support (e.g. exFAT)."""
    lock_dir = path.parent / f"{path.name}.lock"
    deadline = time.monotonic() + 5.0
    acquired = False
    while not acquired:
        try:
            os.mkdir(str(lock_dir), 0o700)
            acquired = True
        except FileExistsError:
            if path.exists():
                return False
            if time.monotonic() >= deadline:
                raise CancelGateError(f"Timed out waiting for update cancel gate lock ({lock_dir})") from None
            time.sleep(0.005)
        except OSError as exc:
            raise CancelGateError(f"Could not acquire update cancel gate lock ({lock_dir}): {exc}") from exc
    try:
        if path.exists():
            return False
        os.replace(str(tmp), str(path))
        return True
    except OSError as exc:
        raise CancelGateError(f"Could not publish update cancel gate ({path}): {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(str(lock_dir))


def _atomic_claim(action_id: Optional[str], state: str, *, log_dir: Optional[Path] = None) -> bool:
    """Publish *state* at the per-action gate path without ever exposing an empty file or replacing a winner."""
    path = gate_path(action_id, log_dir=log_dir)
    if path is None:
        return state == _COMMITTED
    tmp = path.parent / f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(fd, state.encode("utf-8"))
            with contextlib.suppress(OSError):
                os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise CancelGateError(f"Could not prepare update cancel gate ({path}): {exc}") from exc

    published = False
    try:
        try:
            # Hard-linking an already-populated temp file publishes the full payload atomically and
            # fails with FileExistsError if the other side won first — never replacing and never empty.
            os.link(str(tmp), str(path))
            published = True
        except FileExistsError:
            published = False
        except OSError as exc:
            if exc.errno in _NO_HARDLINK_ERRNOS:
                published = _publish_via_lock_dir(tmp, path)
            else:
                raise CancelGateError(f"Could not publish update cancel gate ({path}): {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()

    if published:
        return True
    existing = read_gate_state(action_id, log_dir=log_dir)
    if existing is None:
        raise CancelGateError(f"Update cancel gate ({path}) is unreadable or incomplete")
    return existing == state


def request_cancel(action_id: str, *, log_dir: Optional[Path] = None) -> bool:
    """Atomically claim cancellation for *action_id*; returns ``False`` if commit already won."""
    if not _resolve_action_id(action_id):
        return False
    return _atomic_claim(action_id, _CANCEL, log_dir=log_dir)


def claim_commit(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> bool:
    """Atomically claim the commit boundary; returns ``False`` if cancel already won."""
    return _atomic_claim(action_id, _COMMITTED, log_dir=log_dir)


def is_cancel_requested(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> bool:
    return read_gate_state(action_id, log_dir=log_dir) == _CANCEL


def clear_gate(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> None:
    """Remove per-action gate, lock, and targets files once an update finishes."""
    for path in (gate_path(action_id, log_dir=log_dir), targets_path(action_id, log_dir=log_dir)):
        if path is not None:
            with contextlib.suppress(OSError):
                path.unlink()
    gp = gate_path(action_id, log_dir=log_dir)
    if gp is not None:
        with contextlib.suppress(OSError):
            os.rmdir(str(gp.parent / f"{gp.name}.lock"))
