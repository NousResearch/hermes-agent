"""Endpoint-scoped viewer heartbeats and short-lived interest during ticket exchange."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import secrets
import threading
import time
from pathlib import Path
from typing import Optional

from hermes_constants import hermes_home_key, secure_parent_dir
from utils import atomic_write_text

logger = logging.getLogger(__name__)
_VIEWER_HEARTBEAT_TTL_S = 45.0

# Tokens are per stream so an overlapping reconnect cannot cancel another viewer.
_viewers_lock = threading.Lock()
_active_viewers: set[Path] = set()
_OBSERVER_MAX_TTL_S = 60.0


def endpoint_id(cdp_url: str) -> str:
    """Match the exact browser across processes without writing a credential-bearing URL."""
    return hashlib.sha256(cdp_url.encode()).hexdigest()


def _viewers_dir(home_key: str) -> Path:
    return Path(hermes_home_key(home_key)) / "cache" / "browser" / "viewers"


def _live_deadline(path: Path, now: float) -> bool:
    try:
        deadline = float(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return False
    return now < deadline <= now + _OBSERVER_MAX_TTL_S + 5.0


def _write_deadline(path: Path, ttl: float) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        secure_parent_dir(path)
        # Reclaim abandoned streams and old session IDs on new attachments, not every frame.
        now = time.time()
        if not path.exists():
            for old in path.parent.glob("*.deadline"):
                if not _live_deadline(old, now):
                    with contextlib.suppress(OSError):
                        old.unlink()
        atomic_write_text(path, str(now + ttl), mode=0o600, fsync=False)
    except OSError:
        logger.debug("browser observer deadline write skipped", exc_info=True)


def register_viewer(home_key: str, *, cdp_url: str) -> str:
    token = f"{endpoint_id(cdp_url)}-{secrets.token_urlsafe(12)}"
    path = _viewers_dir(home_key) / f"{token}.deadline"
    with _viewers_lock:
        _active_viewers.add(path)
    return token


def heartbeat_viewer(home_key: str, stream_token: str) -> None:
    path = _viewers_dir(home_key) / f"{stream_token}.deadline"
    with _viewers_lock:
        if path not in _active_viewers:
            return
    _write_deadline(path, _VIEWER_HEARTBEAT_TTL_S)
    # A cancelled WebSocket may have unregistered while the worker was writing.
    with _viewers_lock:
        if path in _active_viewers:
            return
    with contextlib.suppress(OSError):
        path.unlink()


def unregister_viewer(home_key: str, stream_token: str) -> None:
    path = _viewers_dir(home_key) / f"{stream_token}.deadline"
    with _viewers_lock:
        if path not in _active_viewers:
            return
        _active_viewers.remove(path)
    with contextlib.suppress(OSError):
        path.unlink()


def has_active_viewer(home_key: str, *, cdp_url: str) -> bool:
    directory = _viewers_dir(home_key)
    prefix = f"{endpoint_id(cdp_url)}-"
    with _viewers_lock:
        if any(path.parent == directory and path.name.startswith(prefix) for path in _active_viewers):
            return True
    now = time.time()
    return any(_live_deadline(path, now) for path in directory.glob(f"{prefix}*.deadline"))


def _observer_path(home_key: str, session_id: Optional[str], cdp_url: Optional[str]) -> Path:
    key = endpoint_id(cdp_url) if cdp_url else hashlib.sha256(f"session:{session_id}".encode()).hexdigest()
    return _viewers_dir(home_key) / f"{key}.deadline"


def note_observer_interest(home_key: str, *, session_id: Optional[str] = None,
                           cdp_url: Optional[str] = None, ttl_s: float = 30.0) -> None:
    """Bridge the selected chat's tab poll or a specific browser's ticket upgrade until turn end."""
    if session_id or cdp_url:
        _write_deadline(_observer_path(home_key, session_id, cdp_url), max(1.0, min(_OBSERVER_MAX_TTL_S, ttl_s)))


def has_pending_observer(home_key: str, *, session_id: Optional[str] = None,
                         cdp_url: Optional[str] = None, now: Optional[float] = None) -> bool:
    return bool(session_id or cdp_url) and _live_deadline(
        _observer_path(home_key, session_id, cdp_url), time.time() if now is None else now,
    )
