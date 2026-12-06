"""Atomic commit-vs-cancel handshake between ``hermes update`` and ``POST /api/hermes/update/cancel``.

Both sides race on a single per-action gate file created with ``O_CREAT | O_EXCL``
(``<root>/logs/.update-gate-<action_id>``):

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
import os
import re
from pathlib import Path
from typing import Optional

from hermes_constants import get_default_hermes_root, get_hermes_home

_ACTION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_CANCEL = "cancel"
_COMMITTED = "committed"


def _resolve_action_id(action_id: Optional[str]) -> Optional[str]:
    raw = (action_id if action_id is not None else os.environ.get("HERMES_ACTION_ID", "")).strip()
    if not raw or not _ACTION_ID_RE.fullmatch(raw):
        return None
    return raw


def gate_path(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> Optional[Path]:
    """Return the per-action gate file path, or ``None`` when no valid action id is present."""
    aid = _resolve_action_id(action_id)
    if not aid:
        return None
    base = log_dir if log_dir is not None else (get_default_hermes_root(home=get_hermes_home()) / "logs")
    return base / f".update-gate-{aid}"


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


def _atomic_claim(action_id: Optional[str], state: str, *, log_dir: Optional[Path] = None) -> bool:
    path = gate_path(action_id, log_dir=log_dir)
    if path is None:
        return state == _COMMITTED
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return read_gate_state(action_id, log_dir=log_dir) == state
    except OSError:
        # Fail closed when a dashboard action's gate cannot be created so the updater never
        # mutates the checkout without a durable commit claim.
        return False
    try:
        os.write(fd, state.encode("utf-8"))
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)
    return True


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


def is_commit_claimed(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> bool:
    return read_gate_state(action_id, log_dir=log_dir) == _COMMITTED


def clear_gate(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> None:
    path = gate_path(action_id, log_dir=log_dir)
    if path is not None:
        with contextlib.suppress(OSError):
            path.unlink()
