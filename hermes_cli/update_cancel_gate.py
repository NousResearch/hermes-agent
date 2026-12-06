"""Atomic commit-vs-force-vs-cancel handshake between ``hermes update`` and dashboard controls.

All claimants race on a single per-action gate file (``<root>/logs/.update-gate-<action_id>``)
published from an already-populated sibling temp file under one universal non-replacing
protocol: acquire a sibling lock directory via atomic ``os.mkdir``, verify the gate file does
not yet exist, move the populated temp file into place via ``os.replace``, and release the
lock directory. This works identically across POSIX, Windows NTFS, exFAT, and network volumes
without ever exposing an empty gate file or overwriting an existing winner:

- :func:`request_cancel` claims ``"cancel"`` (fails if ``"forced"`` or ``"committed"`` won).
- :func:`claim_force` claims ``"forced"`` before sending any gateway force RPC, making Force
  and Cancel mutually exclusive at admission even across RPC timeouts.
- :func:`claim_commit` claims ``"committed"`` inside ``arm_commit_point`` (succeeds when
  ``"committed"`` or ``"forced"`` won; fails only if ``"cancel"`` won).
"""

from __future__ import annotations

import contextlib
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
_FORCED = "forced"
_COMMITTED = "committed"
_VALID_STATES = frozenset({_CANCEL, _FORCED, _COMMITTED})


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
    """Return ``"cancel"``, ``"forced"``, ``"committed"``, or ``None`` if unclaimed."""
    path = gate_path(action_id, log_dir=log_dir)
    if path is None:
        return None
    try:
        state = path.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    return state if state in _VALID_STATES else None


def _publish_via_lock_dir(tmp: Path, path: Path, *, promote_from: Optional[str] = None) -> bool:
    """Universal atomic no-replace publish (with optional ``forced -> committed`` promotion)."""
    lock_dir = path.parent / f"{path.name}.lock"
    deadline = time.monotonic() + 5.0
    acquired = False
    while not acquired:
        try:
            os.mkdir(str(lock_dir), 0o700)
            acquired = True
        except FileExistsError:
            if path.exists() and promote_from is None:
                return False
            if time.monotonic() >= deadline:
                raise CancelGateError(f"Timed out waiting for update cancel gate lock ({lock_dir})") from None
            time.sleep(0.005)
        except OSError as exc:
            raise CancelGateError(f"Could not acquire update cancel gate lock ({lock_dir}): {exc}") from exc
    try:
        if path.exists():
            if promote_from is None:
                return False
            try:
                current = path.read_text(encoding="utf-8-sig").strip()
            except OSError:
                return False
            if current != promote_from:
                return False
        os.replace(str(tmp), str(path))
        return True
    except OSError as exc:
        raise CancelGateError(f"Could not publish update cancel gate ({path}): {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(str(lock_dir))


def _atomic_claim(
    action_id: Optional[str],
    state: str,
    *,
    accept_existing: frozenset[str],
    promote_from: Optional[str] = None,
    log_dir: Optional[Path] = None,
) -> bool:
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

    try:
        published = _publish_via_lock_dir(tmp, path, promote_from=promote_from)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()

    if published:
        return True
    existing = read_gate_state(action_id, log_dir=log_dir)
    if existing is None:
        raise CancelGateError(f"Update cancel gate ({path}) is unreadable or incomplete")
    return existing in accept_existing


def request_cancel(action_id: str, *, log_dir: Optional[Path] = None) -> bool:
    """Atomically claim cancellation for *action_id*; returns ``False`` if force or commit already won."""
    if not _resolve_action_id(action_id):
        return False
    return _atomic_claim(action_id, _CANCEL, accept_existing=frozenset({_CANCEL}), log_dir=log_dir)


def claim_force(action_id: str, *, log_dir: Optional[Path] = None) -> bool:
    """Atomically claim Force admission for *action_id*; mutually exclusive with :func:`request_cancel`."""
    if not _resolve_action_id(action_id):
        return False
    return _atomic_claim(action_id, _FORCED, accept_existing=frozenset({_FORCED}), log_dir=log_dir)


def claim_commit(action_id: Optional[str] = None, *, log_dir: Optional[Path] = None) -> bool:
    """Atomically claim the commit boundary (promoting ``forced -> committed``); fails only if cancelled."""
    return _atomic_claim(
        action_id,
        _COMMITTED,
        accept_existing=frozenset({_COMMITTED}),
        promote_from=_FORCED,
        log_dir=log_dir,
    )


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


_CANCELLED_ACTIONS_LIMIT = 64
_CANCELLED_ACTION_STATES = frozenset({"cancelling", "cancelled"})


def cancelled_actions_path(*, log_dir: Optional[Path] = None) -> Path:
    """Bounded registry of action IDs whose cancellation won the pre-commit gate."""
    return _gate_base(log_dir) / ".update-cancelled-actions.json"


def _read_cancelled_actions_map(path: Path) -> dict[str, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in raw.items()
        if isinstance(k, str) and _ACTION_ID_RE.fullmatch(k) and v in _CANCELLED_ACTION_STATES
    }


def record_cancelled_action(
    action_id: Optional[str],
    *,
    finished: bool = False,
    log_dir: Optional[Path] = None,
) -> None:
    """Durably record a winning cancellation keyed by *action_id* (never evicted by log tails)."""
    aid = _resolve_action_id(action_id)
    if not aid:
        return
    path = cancelled_actions_path(log_dir=log_dir)
    lock_dir = path.parent / f"{path.name}.lock"
    target_state = "cancelled" if finished else "cancelling"
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 2.0
    acquired = False
    while not acquired:
        try:
            os.mkdir(str(lock_dir), 0o700)
            acquired = True
        except FileExistsError:
            if time.monotonic() >= deadline:
                return
            time.sleep(0.005)
        except OSError:
            return
    try:
        data = _read_cancelled_actions_map(path)
        prev = data.get(aid)
        if prev == "cancelled" and target_state == "cancelling":
            return
        data.pop(aid, None)
        data[aid] = target_state
        while len(data) > _CANCELLED_ACTIONS_LIMIT:
            oldest = next(iter(data))
            data.pop(oldest, None)
        tmp = path.parent / f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(str(tmp), str(path))
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()
    except OSError:
        return
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(str(lock_dir))


def mark_prior_cancelling_finished(
    *,
    except_action_id: Optional[str] = None,
    log_dir: Optional[Path] = None,
) -> None:
    """Promote earlier ``"cancelling"`` entries to ``"cancelled"`` once a newer update spawns."""
    path = cancelled_actions_path(log_dir=log_dir)
    if not path.is_file():
        return
    lock_dir = path.parent / f"{path.name}.lock"
    deadline = time.monotonic() + 2.0
    acquired = False
    while not acquired:
        try:
            os.mkdir(str(lock_dir), 0o700)
            acquired = True
        except FileExistsError:
            if time.monotonic() >= deadline:
                return
            time.sleep(0.005)
        except OSError:
            return
    try:
        data = _read_cancelled_actions_map(path)
        changed = False
        for aid, state in list(data.items()):
            if aid != except_action_id and state == "cancelling":
                data[aid] = "cancelled"
                changed = True
        if not changed:
            return
        tmp = path.parent / f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(str(tmp), str(path))
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()
    except OSError:
        return
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(str(lock_dir))


def read_cancelled_action_state(action_id: Optional[str], *, log_dir: Optional[Path] = None) -> Optional[str]:
    """Return ``"cancelling"``, ``"cancelled"``, or ``None`` for *action_id*."""
    aid = _resolve_action_id(action_id)
    if not aid:
        return None
    return _read_cancelled_actions_map(cancelled_actions_path(log_dir=log_dir)).get(aid)
