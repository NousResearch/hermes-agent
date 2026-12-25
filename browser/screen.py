"""Profile-scoped CDP browser discovery and live screencast streaming.

Discovers every streamable Chromium/CDP browser active for a profile (in-process ``browser_exec``
sessions, live ``CDPSupervisor`` endpoints, ``/browser connect`` overrides, and live launcher
records on disk), lists their page targets with session ownership metadata, and streams any target
over CDP ``Page.startScreencast`` as compact framed JPEG packets with an instant initial capture.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import secrets
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

from agent.proxy_bypass import loopback_connect_kwargs
from agent.redaction.cdp_path import redact_cdp_url
from hermes_constants import hermes_home_key, secure_parent_dir

logger = logging.getLogger(__name__)

_TARGETS_CDP_TIMEOUT_S = 3.0
_SCREENCAST_MAX_DIM = 2000
_SCREENCAST_MIN_DIM = 320
_SCREENCAST_DEFAULT_W = 1280
_SCREENCAST_DEFAULT_H = 900
_SCREENCAST_DEFAULT_QUALITY = 70
_INITIAL_CAPTURE_TIMEOUT_S = 3.0
_VIEWER_HEARTBEAT_TTL_S = 45.0


class TabClosedError(RuntimeError):
    """Raised when the watched browser tab closes or its browser exits."""


@dataclass(frozen=True)
class BrowserEndpoint:
    cdp_url: str
    backend: str  # "local" | "real_profile" | "cloud" | "cdp_override"
    resizable: bool
    owner_task_ids: frozenset[str]
    owned_target_ids: frozenset[str]
    driven_target_ids: frozenset[str]
    session_by_target: dict[str, str]
    fallback_session_id: Optional[str]


# Active stream registrations per profile home_key (keyed by unique stream token, never by
# viewer_id, so overlapping reconnects/sharpen streams never cancel each other), mirrored as
# expiring heartbeat files under <HERMES_HOME>/cache/browser/viewers/ for cross-process workers.
_viewers_lock = threading.Lock()
_active_viewers: dict[str, dict[str, Optional[str]]] = {}
_cancelled_viewers: dict[str, None] = {}
# Short-lived observer interest deadlines (set by browser.observe so a fast turn finishing while a
# viewer is upgrading /api/browser/ws does not tear down that endpoint's Chromium).
_observer_until: dict[str, dict[Optional[str], float]] = {}
_OBSERVER_DEADLINE_NAME = "observer.deadline"
_OBSERVER_MAX_TTL_S = 60.0


def _viewers_dir(home_key: str) -> Path:
    return Path(home_key) / "cache" / "browser" / "viewers"


def _write_viewer_heartbeat(home_key: str, stream_token: str, cdp_url: Optional[str] = None) -> None:
    safe_token = "".join(ch for ch in stream_token if ch.isalnum() or ch in ("-", "_"))[:48]
    if not safe_token:
        return
    hb = _viewers_dir(home_key) / f"{safe_token}.hb"
    try:
        hb.parent.mkdir(parents=True, exist_ok=True)
        secure_parent_dir(hb)
        payload = f"{time.time():.3f}\n" if not cdp_url else f"{time.time():.3f}\t{cdp_url}\n"
        fd = os.open(hb, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        logger.debug("browser viewer heartbeat write skipped", exc_info=True)


def _remove_viewer_heartbeat(home_key: str, stream_token: str) -> None:
    safe_token = "".join(ch for ch in stream_token if ch.isalnum() or ch in ("-", "_"))[:48]
    if not safe_token:
        return
    with contextlib.suppress(OSError):
        (_viewers_dir(home_key) / f"{safe_token}.hb").unlink()


def register_viewer(home_key: str, stream_token: Optional[str] = None, *, cdp_url: Optional[str] = None) -> str:
    """Register one active viewer stream for *home_key* and return its unique stream token."""
    key = hermes_home_key(home_key)
    token = (stream_token or "").strip() or f"s-{secrets.token_urlsafe(12)}"
    with _viewers_lock:
        if token in _cancelled_viewers:
            _cancelled_viewers.pop(token, None)
            return token
        _active_viewers.setdefault(key, {})[token] = cdp_url
        _write_viewer_heartbeat(key, token, cdp_url)
    return token


def heartbeat_viewer(home_key: str, stream_token: str) -> None:
    """Refresh *stream_token*'s cross-process heartbeat while the stream stays connected."""
    key = hermes_home_key(home_key)
    with _viewers_lock:
        bucket = _active_viewers.get(key)
        if not bucket or stream_token not in bucket:
            return
        _write_viewer_heartbeat(key, stream_token, bucket[stream_token])


def unregister_viewer(home_key: str, stream_token: str) -> None:
    key = hermes_home_key(home_key)
    with _viewers_lock:
        bucket = _active_viewers.get(key)
        was_active = bucket is not None and stream_token in bucket
        if bucket is not None:
            bucket.pop(stream_token, None)
            if not bucket:
                _active_viewers.pop(key, None)
        if not was_active and stream_token:
            if len(_cancelled_viewers) >= 1024:
                _cancelled_viewers.pop(next(iter(_cancelled_viewers)), None)
            _cancelled_viewers[stream_token] = None
        _remove_viewer_heartbeat(key, stream_token)


def has_active_viewer(home_key: Optional[str] = None, *, cdp_url: Optional[str] = None, now: Optional[float] = None) -> bool:
    key = hermes_home_key(home_key) if home_key else hermes_home_key()
    with _viewers_lock:
        bucket = _active_viewers.get(key)
        if bucket:
            if cdp_url is None:
                return True
            if any(watched is None or watched == cdp_url for watched in bucket.values()):
                return True
    # Cross-process check: read expiring per-stream heartbeats written by the gateway/dashboard.
    vdir = _viewers_dir(key)
    if not vdir.is_dir():
        return False
    current = time.time() if now is None else now
    found = False
    try:
        entries = list(vdir.glob("*.hb"))
    except OSError:
        return False
    for hb in entries:
        try:
            raw = hb.read_text(encoding="utf-8").strip()
            parts = raw.split("\t", 1) if raw else []
            ts = float(parts[0]) if parts and parts[0] else hb.stat().st_mtime
            watched_url = parts[1] if len(parts) > 1 and parts[1] else None
        except (OSError, ValueError):
            with contextlib.suppress(OSError):
                hb.unlink()
            continue
        if (current - ts) <= _VIEWER_HEARTBEAT_TTL_S and (ts - current) <= 60.0:
            if cdp_url is None or watched_url is None or watched_url == cdp_url:
                found = True
        else:
            with contextlib.suppress(OSError):
                hb.unlink()
    return found


def note_observer_interest(home_key: Optional[str] = None, *, ttl_s: float = 30.0, cdp_url: Optional[str] = None) -> None:
    """Record a short-lived observer handshake window (``browser.observe``) so a fast turn
    finishing before ``/api/browser/ws`` upgrades defers per-turn browser cleanup."""
    key = hermes_home_key(home_key) if home_key else hermes_home_key()
    bounded = max(1.0, min(_OBSERVER_MAX_TTL_S, float(ttl_s)))
    deadline = time.time() + bounded
    with _viewers_lock:
        per_url = _observer_until.setdefault(key, {})
        prev = per_url.get(cdp_url, 0.0)
        deadline = max(deadline, prev)
        per_url[cdp_url] = deadline
    path = _viewers_dir(key) / _OBSERVER_DEADLINE_NAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        secure_parent_dir(path)
        payload = f"{deadline:.3f}\n" if not cdp_url else f"{deadline:.3f}\t{cdp_url}\n"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        logger.debug("browser observer deadline write skipped", exc_info=True)


def clear_observer_interest(home_key: Optional[str] = None) -> None:
    """Clear any pending observer grace deadline for *home_key*."""
    key = hermes_home_key(home_key) if home_key else hermes_home_key()
    with _viewers_lock:
        _observer_until.pop(key, None)
    with contextlib.suppress(OSError):
        (_viewers_dir(key) / _OBSERVER_DEADLINE_NAME).unlink()


def has_pending_observer(home_key: Optional[str] = None, *, cdp_url: Optional[str] = None, now: Optional[float] = None) -> bool:
    """True while a recent ``browser.observe`` grace window is active for *cdp_url* (or any endpoint when None)."""
    key = hermes_home_key(home_key) if home_key else hermes_home_key()
    current = time.time() if now is None else now
    with _viewers_lock:
        per_url = _observer_until.get(key)
        if per_url:
            expired_keys: list[Optional[str]] = []
            for watched_url, mem_deadline in per_url.items():
                if current < mem_deadline and (mem_deadline - current) <= _OBSERVER_MAX_TTL_S + 5.0:
                    if cdp_url is None or watched_url is None or watched_url == cdp_url:
                        return True
                elif now is None:
                    expired_keys.append(watched_url)
            for k in expired_keys:
                per_url.pop(k, None)
            if not per_url:
                _observer_until.pop(key, None)
    path = _viewers_dir(key) / _OBSERVER_DEADLINE_NAME
    try:
        raw = path.read_text(encoding="utf-8").strip()
        parts = raw.split("\t", 1) if raw else []
        deadline = float(parts[0])
        watched_url = parts[1] if len(parts) > 1 and parts[1] else None
    except (OSError, ValueError):
        return False
    if current < deadline and (deadline - current) <= _OBSERVER_MAX_TTL_S + 5.0:
        return cdp_url is None or watched_url is None or watched_url == cdp_url
    if now is None:
        with contextlib.suppress(OSError):
            path.unlink()
    return False


def _session_matches_cdp_url(session_info: dict[str, Any], cdp_url: Optional[str]) -> bool:
    """True when *session_info* refers to *cdp_url* (or *cdp_url* is None for unscoped callers)."""
    if cdp_url is None:
        return True
    s_cdp = session_info.get("cdp_url")
    if isinstance(s_cdp, str) and s_cdp == cdp_url:
        return True
    sup = session_info.get("supervisor")
    if sup is not None and getattr(sup, "cdp_url", None) == cdp_url:
        return True
    if (session_info.get("features") or {}).get("local"):
        from browser import session_lifecycle
        lkey = session_info.get("launcher_key")
        if lkey:
            with session_lifecycle._launched_lock:
                lb = session_lifecycle._launched_browsers.get(lkey)
            if lb is not None and getattr(lb, "ws_url", None) == cdp_url:
                return True
    return False


def touch_profile_browser_activity(home_key: Optional[str] = None, *, cdp_url: Optional[str] = None) -> None:
    """Stamp activity on active browser sessions belonging to *home_key* (scoped to *cdp_url* when
    provided) and refresh Bot Desktop activity when that browser runs on Bot Desktop."""
    from browser import session as bs

    target_home = hermes_home_key(home_key) if home_key else hermes_home_key()
    now = time.time()
    touched_desktop = False
    with bs._cleanup_lock:
        for cache_key, info in bs._active_sessions.items():
            owner_home = info.get("home_key") or bs._session_owner_homes.get(cache_key)
            if not owner_home or hermes_home_key(owner_home) != target_home:
                continue
            if not _session_matches_cdp_url(info, cdp_url):
                continue
            bs._session_last_activity[cache_key] = now
            if (info.get("features") or {}).get("local"):
                touched_desktop = True
    if touched_desktop or cdp_url is None:
        with contextlib.suppress(Exception):  # health: allow BLE001 -- optional Linux Bot Desktop module
            from bots.desktop import runtime as _bd_runtime
            if _bd_runtime.published_env().get("DISPLAY"):
                _bd_runtime.touch_activity()


def clamp_screencast_options(
    max_width: Optional[int],
    max_height: Optional[int],
    quality: Optional[int],
) -> tuple[int, int, int]:
    w = _SCREENCAST_DEFAULT_W if max_width is None else int(max_width)
    h = _SCREENCAST_DEFAULT_H if max_height is None else int(max_height)
    q = _SCREENCAST_DEFAULT_QUALITY if quality is None else int(quality)
    return (
        max(_SCREENCAST_MIN_DIM, min(_SCREENCAST_MAX_DIM, w)),
        max(_SCREENCAST_MIN_DIM, min(_SCREENCAST_MAX_DIM, h)),
        max(30, min(90, q)),
    )


def encode_frame(
    jpeg: bytes,
    *,
    css_width: float,
    css_height: float,
    url: Optional[str] = None,
    scroll_x: float = 0.0,
    scroll_y: float = 0.0,
    ts: Optional[float] = None,
) -> bytes:
    """Pack one screencast frame as ``[4-byte big-endian header len][UTF-8 JSON header][JPEG]``."""
    header = {
        "url": url or "",
        "css_width": round(float(css_width), 2),
        "css_height": round(float(css_height), 2),
        "scroll_x": round(float(scroll_x), 2),
        "scroll_y": round(float(scroll_y), 2),
        "ts": round(time.time() if ts is None else float(ts), 3),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + jpeg


def _backend_label(features: dict[str, Any]) -> str:
    if features.get("real_profile"):
        return "real_profile"
    if features.get("cdp_override"):
        return "cdp_override"
    if features.get("local"):
        return "local"
    return "cloud"


def _is_resizable(info: dict[str, Any]) -> bool:
    features = info.get("features") or {}
    if features.get("real_profile") or features.get("cdp_override"):
        return False
    return bool(features.get("local"))


def _read_devtools_ws_url(user_data_dir: str) -> Optional[str]:
    """Read ``DevToolsActivePort`` for a live Chromium record on disk (cross-process fallback)."""
    from browser import launcher

    found = launcher._read_devtools_file(user_data_dir)
    if found is None:
        return None
    port, ws_path = found
    return f"ws://127.0.0.1:{port}{ws_path}"


def _disk_chromium_endpoints(home_key: str) -> list[str]:
    """Live throwaway and persistent Chromium endpoints recorded on disk for *home_key* (e.g. from a CLI or worker)."""
    from browser import launcher

    expected_home = hermes_home_key(home_key)
    record_dirs: list[Path] = [launcher._records_dir(home_key)]
    shared_root = launcher._shared_profiles_root()
    if launcher._is_private_dir(shared_root):
        try:
            record_dirs.extend(sorted(p for p in shared_root.iterdir() if p.is_dir()))
        except OSError:
            pass
    found: list[str] = []
    for records_dir in record_dirs:
        if not launcher._is_private_dir(records_dir):
            continue
        try:
            paths = sorted(records_dir.glob("*.json"))
        except OSError:
            continue
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not launcher._owner_alive(data):
                continue
            record_home = data.get("home_key")
            if not isinstance(record_home, str) or not record_home or hermes_home_key(record_home) != expected_home:
                continue
            pid = data.get("pid")
            if isinstance(pid, int) and not launcher._pid_alive(pid):
                continue
            udd = data.get("user_data_dir")
            if isinstance(udd, str) and udd:
                ws_url = _read_devtools_ws_url(udd)
                if ws_url:
                    found.append(ws_url)
    return found


def _merge_endpoint(
    bucket: dict[str, dict[str, Any]],
    cdp_url: str,
    *,
    backend: str,
    resizable: bool,
    authoritative: bool = False,
    owner_task_id: Optional[str] = None,
    owned_targets: set[str] | None = None,
    driven_target: Optional[str] = None,
) -> None:
    if not cdp_url or not cdp_url.startswith(("ws://", "wss://")):
        return
    entry: Optional[dict[str, Any]] = bucket.get(cdp_url)
    if entry is None:
        entry = {
            "backend": backend,
            "resizable": resizable,
            "authoritative": authoritative,
            "owner_task_ids": set(),
            "owned_target_ids": set(),
            "driven_target_ids": set(),
            "session_by_target": {},
            "fallback_session_id": None,
        }
        bucket[cdp_url] = entry
    elif authoritative and not entry["authoritative"]:
        entry["backend"] = backend
        entry["resizable"] = resizable
        entry["authoritative"] = True
    elif authoritative and entry["authoritative"]:
        # Fail closed on resize eligibility if any authoritative session says not resizable.
        if not resizable:
            entry["resizable"] = False
            entry["backend"] = backend
    elif not entry["authoritative"] and not resizable:
        entry["resizable"] = False
        entry["backend"] = backend
    if owner_task_id:
        entry["owner_task_ids"].add(owner_task_id)
        if entry["fallback_session_id"] is None:
            entry["fallback_session_id"] = owner_task_id
    if owned_targets:
        entry["owned_target_ids"].update(owned_targets)
        if owner_task_id:
            for tid in owned_targets:
                entry["session_by_target"].setdefault(tid, owner_task_id)
    if driven_target:
        entry["driven_target_ids"].add(driven_target)
        if owner_task_id:
            entry["session_by_target"][driven_target] = owner_task_id


def _endpoint_netloc(url: str) -> Optional[tuple[str, int]]:
    parsed = urlparse(url)
    if parsed.hostname and parsed.port:
        return (parsed.hostname.lower(), parsed.port)
    return None


# Short-lived memoization of resolve_cdp_override() so per-keystroke endpoint checks do not
# trigger a fresh /json/version HTTP probe on every input batch when browser.cdp_url is http://.
_CDP_OVERRIDE_CACHE_TTL_S = 5.0
_cdp_override_cache_lock = threading.Lock()
_cdp_override_cache: dict[tuple[str, str], tuple[float, str]] = {}


def _resolve_cdp_override_cached(home_key: str, raw: str, resolver) -> str:
    now = time.monotonic()
    key = (home_key, raw)
    with _cdp_override_cache_lock:
        hit = _cdp_override_cache.get(key)
        if hit is not None and now - hit[0] < _CDP_OVERRIDE_CACHE_TTL_S:
            return hit[1]
    resolved = resolver(raw)
    with _cdp_override_cache_lock:
        if len(_cdp_override_cache) >= 64:
            _cdp_override_cache.clear()
        _cdp_override_cache[key] = (time.monotonic(), resolved)
    return resolved


def discover_profile_endpoints(home_key: Optional[str] = None) -> list[BrowserEndpoint]:
    """Return every live streamable CDP endpoint belonging to *home_key* (current profile by default)."""
    from browser import session as bs, session_cdp, session_lifecycle
    from browser.supervisor import SUPERVISOR_REGISTRY

    target_home = hermes_home_key(home_key) if home_key else hermes_home_key()
    bucket: dict[str, dict[str, Any]] = {}
    skipped_urls: set[str] = set()
    skipped_netlocs: set[tuple[str, int]] = set()
    skipped_tasks: set[str] = set()

    def _is_skipped(url: str, task_id: Optional[str] = None) -> bool:
        if url in skipped_urls:
            return True
        if task_id and task_id in skipped_tasks:
            return True
        netloc = _endpoint_netloc(url)
        return netloc is not None and netloc in skipped_netlocs

    with bs._cleanup_lock:
        active_items = list(bs._active_sessions.items())
        owner_homes = dict(bs._session_owner_homes)

    for cache_key, info in active_items:
        item_home = info.get("home_key") or owner_homes.get(cache_key)
        if item_home and hermes_home_key(item_home) != target_home:
            continue
        features = info.get("features") or {}
        cdp_url = str(info.get("cdp_url") or "")
        owner = str(info.get("owner_task_id") or bs.owner_task_id(cache_key) or "")
        if features.get("lightpanda"):
            if cdp_url:
                skipped_urls.add(cdp_url)
                if (netloc := _endpoint_netloc(cdp_url)) is not None:
                    skipped_netlocs.add(netloc)
            if owner:
                skipped_tasks.add(owner)
            if cache_key:
                skipped_tasks.add(str(cache_key))
            continue
        if bs._backend_dead(info):
            continue
        if not cdp_url:
            continue
        with session_lifecycle._tab_state_lock:
            owned = set(session_lifecycle._session_targets.get(cache_key, ()))
        owned.update(t for t in (info.get("target_ids") or ()) if isinstance(t, str) and t)
        driven = session_lifecycle._supervisor_driven_target(cache_key, info)
        _merge_endpoint(
            bucket,
            cdp_url,
            backend=_backend_label(features),
            resizable=_is_resizable(info),
            authoritative=True,
            owner_task_id=owner or None,
            owned_targets=owned,
            driven_target=driven,
        )

    with SUPERVISOR_REGISTRY._lock:
        sup_items = [
            (tid, sup)
            for tid, sup in SUPERVISOR_REGISTRY._by_task.items()
            if SUPERVISOR_REGISTRY._home_by_task.get(tid) == target_home
        ]
    for tid, sup in sup_items:
        if not sup.cdp_url or _is_skipped(sup.cdp_url, tid):
            continue
        driven = getattr(sup, "_driven_target_id", None)
        _merge_endpoint(
            bucket,
            sup.cdp_url,
            backend="cdp_override",
            resizable=False,
            authoritative=False,
            owner_task_id=tid,
            driven_target=driven if isinstance(driven, str) and driven else None,
        )

    cdp_override = session_cdp.get_cdp_override_raw()
    if cdp_override:
        resolved = _resolve_cdp_override_cached(target_home, cdp_override, session_cdp.resolve_cdp_override)
        if not _is_skipped(resolved):
            _merge_endpoint(bucket, resolved, backend="cdp_override", resizable=False, authoritative=True)

    for ws_url in _disk_chromium_endpoints(target_home):
        if not _is_skipped(ws_url):
            _merge_endpoint(bucket, ws_url, backend="local", resizable=True, authoritative=False)

    return [
        BrowserEndpoint(
            cdp_url=url,
            backend=meta["backend"],
            resizable=meta["resizable"],
            owner_task_ids=frozenset(meta["owner_task_ids"]),
            owned_target_ids=frozenset(meta["owned_target_ids"]),
            driven_target_ids=frozenset(meta["driven_target_ids"]),
            session_by_target=dict(meta["session_by_target"]),
            fallback_session_id=meta["fallback_session_id"],
        )
        for url, meta in bucket.items()
    ]


def _query_cdp_targets(cdp_url: str, *, timeout: float = _TARGETS_CDP_TIMEOUT_S) -> Optional[list[dict[str, Any]]]:
    """List page targets on *cdp_url* over one short-lived CDP call; None if unreachable."""
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect

    deadline = time.monotonic() + timeout
    open_timeout = max(0.2, min(2.0, deadline - time.monotonic()))
    try:
        with connect(
            cdp_url,
            open_timeout=open_timeout,
            close_timeout=0.5,
            max_size=4 * 1024 * 1024,
            **loopback_connect_kwargs(cdp_url),
        ) as ws:
            ws.send(json.dumps({"id": 1, "method": "Target.getTargets"}))
            while (remaining := deadline - time.monotonic()) > 0:
                msg = json.loads(ws.recv(timeout=remaining))
                if msg.get("id") == 1:
                    if "error" in msg:
                        return None
                    infos = (msg.get("result") or {}).get("targetInfos") or []
                    return [t for t in infos if isinstance(t, dict) and t.get("type") == "page" and t.get("targetId")]
    except (OSError, TimeoutError, ValueError, RuntimeError, WebSocketException) as exc:
        logger.debug("browser screen: Target.getTargets failed on %s: %s", redact_cdp_url(cdp_url), redact_cdp_url(exc))
    return None


def _target_session_owner(ep: BrowserEndpoint, tid: str) -> Optional[str]:
    """Positive per-target attribution only: unassigned tabs stay unowned so shared or persistent
    local Chromium instances never attribute pre-existing tabs to an unrelated session."""
    return ep.session_by_target.get(tid)


def list_profile_tabs(
    *,
    session_id: Optional[str] = None,
    only_owned: bool = False,
    home_key: Optional[str] = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """List open page targets across this profile's live browsers. Returns ``(running, tabs)``."""
    endpoints = discover_profile_endpoints(home_key)
    if not endpoints:
        return False, []
    running = False
    tabs: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    wanted = (session_id or "").strip()

    for ep in endpoints:
        raw_targets = _query_cdp_targets(ep.cdp_url)
        if raw_targets is None:
            continue
        running = True
        for info in raw_targets:
            tid = str(info.get("targetId") or "")
            if not tid or tid in seen_targets:
                continue
            seen_targets.add(tid)
            tab_session = _target_session_owner(ep, tid)
            owned = bool(wanted and tab_session == wanted)
            driven = bool(tid in ep.driven_target_ids and (not wanted or tab_session == wanted))
            if only_owned and wanted and not owned and not driven:
                continue
            tabs.append(
                {
                    "target_id": tid,
                    "url": str(info.get("url") or ""),
                    "title": str(info.get("title") or ""),
                    "session_id": tab_session,
                    "owned": owned,
                    "driven": driven,
                    "resizable": ep.resizable,
                    "backend": ep.backend,
                }
            )
    return running, tabs


def resolve_target(
    target_id: str,
    *,
    home_key: Optional[str] = None,
) -> Optional[tuple[BrowserEndpoint, dict[str, Any]]]:
    """Find the live endpoint and target info dict for *target_id* in this profile, or None."""
    wanted = (target_id or "").strip()
    if not wanted:
        return None
    for ep in discover_profile_endpoints(home_key):
        raw_targets = _query_cdp_targets(ep.cdp_url)
        if raw_targets is None:
            continue
        for info in raw_targets:
            if info.get("targetId") == wanted:
                return ep, {
                    "target_id": wanted,
                    "url": str(info.get("url") or ""),
                    "title": str(info.get("title") or ""),
                    "session_id": _target_session_owner(ep, wanted),
                    "owned": False,
                    "driven": wanted in ep.driven_target_ids,
                    "resizable": ep.resizable,
                    "backend": ep.backend,
                }
    return None


async def _cdp_call_async(
    ws: Any,
    pending: dict[int, asyncio.Future],
    next_id: list[int],
    method: str,
    params: Optional[dict[str, Any]] = None,
    *,
    session_id: Optional[str] = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    call_id = next_id[0]
    next_id[0] += 1
    payload: dict[str, Any] = {"id": call_id, "method": method}
    if params:
        payload["params"] = params
    if session_id:
        payload["sessionId"] = session_id
    fut: asyncio.Future = asyncio.get_running_loop().create_future()
    pending[call_id] = fut
    await ws.send(json.dumps(payload))
    try:
        return await asyncio.wait_for(fut, timeout=timeout)
    finally:
        pending.pop(call_id, None)


def _extract_viewport_metrics(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    vp = metrics.get("cssVisualViewport") or metrics.get("visualViewport") or {}
    layout = metrics.get("cssLayoutViewport") or metrics.get("layoutViewport") or {}
    width = float(vp.get("clientWidth") or layout.get("clientWidth") or 1280)
    height = float(vp.get("clientHeight") or layout.get("clientHeight") or 720)
    scroll_x = float(vp.get("pageX") or layout.get("pageX") or 0.0)
    scroll_y = float(vp.get("pageY") or layout.get("pageY") or 0.0)
    return width, height, scroll_x, scroll_y


async def stream_target(
    cdp_url: str,
    target_id: str,
    *,
    max_width: int,
    max_height: int,
    quality: int,
    on_ready: Callable[[dict[str, Any], Optional[int]], Awaitable[None]],
    on_meta: Callable[[dict[str, Any], Optional[int]], Awaitable[None]],
    on_frame: Callable[[bytes, Optional[int]], Awaitable[None]],
    stop_event: asyncio.Event,
    capture_epoch: Optional[Callable[[], Optional[int]]] = None,
) -> None:
    """Attach to *target_id* over CDP and stream JPEG frames until *stop_event* or tab close."""
    import websockets

    pending: dict[int, asyncio.Future] = {}
    next_id = [1]
    meta_state = {"url": "", "title": ""}
    tab_closed = asyncio.Event()
    # Bounded 2-slot drop-oldest queue decouples downstream viewer backpressure from the CDP
    # reader loop so Page.screencastFrameAck is never stalled.
    out_queue: asyncio.Queue[tuple[str, Any, Optional[int]]] = asyncio.Queue(maxsize=2)
    page_sid_box: list[Optional[str]] = [None]

    async def cdp(method: str, params: Optional[dict[str, Any]] = None, *, session_id: Optional[str] = None, timeout: float = 10.0) -> dict[str, Any]:
        return await _cdp_call_async(ws, pending, next_id, method, params, session_id=session_id, timeout=timeout)

    def _enqueue_out(kind: str, payload: Any, epoch: Optional[int]) -> None:
        if out_queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                out_queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            out_queue.put_nowait((kind, payload, epoch))

    async def _current_capture_epoch() -> tuple[bool, Optional[int]]:
        if capture_epoch is None:
            return True, None
        epoch = await asyncio.to_thread(capture_epoch)
        return (epoch is not None), epoch

    async def _on_screencast_frame(params: dict[str, Any], sid: Optional[str]) -> None:
        if sid != page_sid_box[0]:
            return
        raw_b64 = params.get("data")
        ack_id = params.get("sessionId")
        md = params.get("metadata") or {}
        if isinstance(ack_id, int):
            task = asyncio.create_task(_ack_frame(ack_id))
            ack_tasks.add(task)
            task.add_done_callback(ack_tasks.discard)
        allowed, cap_epoch = await _current_capture_epoch()
        if not allowed:
            return
        if isinstance(raw_b64, str) and raw_b64:
            jpeg = base64.b64decode(raw_b64)
            w = float(md.get("deviceWidth") or max_width)
            h = float(md.get("deviceHeight") or max_height)
            packet = encode_frame(
                jpeg,
                css_width=w,
                css_height=h,
                url=meta_state["url"],
                scroll_x=float(md.get("scrollOffsetX") or 0.0),
                scroll_y=float(md.get("scrollOffsetY") or 0.0),
                ts=md.get("timestamp"),
            )
            _enqueue_out("frame", packet, cap_epoch)

    async def _on_frame_navigated(params: dict[str, Any], sid: Optional[str]) -> None:
        if sid != page_sid_box[0]:
            return
        frame = params.get("frame") or {}
        if not frame.get("parentId"):
            new_url = str(frame.get("url") or "")
            if new_url and new_url != meta_state["url"]:
                meta_state["url"] = new_url
                allowed, cap_epoch = await _current_capture_epoch()
                if allowed:
                    _enqueue_out("meta", {"type": "meta", "url": meta_state["url"], "title": meta_state["title"]}, cap_epoch)

    async def _on_target_info_changed(params: dict[str, Any], _sid: Optional[str]) -> None:
        info = params.get("targetInfo") or {}
        if info.get("targetId") == target_id:
            new_url = str(info.get("url") or meta_state["url"])
            new_title = str(info.get("title") or "")
            if new_url != meta_state["url"] or new_title != meta_state["title"]:
                meta_state["url"], meta_state["title"] = new_url, new_title
                allowed, cap_epoch = await _current_capture_epoch()
                if allowed:
                    _enqueue_out("meta", {"type": "meta", "url": new_url, "title": new_title}, cap_epoch)

    async def _on_target_destroyed(params: dict[str, Any], _sid: Optional[str]) -> None:
        if params.get("targetId") == target_id:
            tab_closed.set()

    async def _on_target_detached(params: dict[str, Any], _sid: Optional[str]) -> None:
        if params.get("sessionId") == page_sid_box[0]:
            tab_closed.set()

    event_handlers = {
        "Page.screencastFrame": _on_screencast_frame,
        "Page.frameNavigated": _on_frame_navigated,
        "Target.targetInfoChanged": _on_target_info_changed,
        "Target.targetDestroyed": _on_target_destroyed,
        "Target.detachedFromTarget": _on_target_detached,
    }

    async def _handle_event(method: str, params: dict[str, Any], sid: Optional[str]) -> None:
        if handler := event_handlers.get(method):
            await handler(params, sid)

    ack_tasks: set[asyncio.Task] = set()

    async def _ack_frame(frame_session_id: int) -> None:
        try:
            if page_sid_box[0]:
                await cdp("Page.screencastFrameAck", {"sessionId": frame_session_id}, session_id=page_sid_box[0], timeout=5.0)
        except Exception as exc:  # health: allow BLE001 -- ack after close/detach is harmless
            logger.debug("screencastFrameAck skipped: %s", redact_cdp_url(exc))

    async def _reader() -> None:
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = pending.pop(msg["id"], None)
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(str(msg["error"])))
                        else:
                            fut.set_result(msg.get("result") or {})
                elif method := msg.get("method"):
                    await _handle_event(method, msg.get("params") or {}, msg.get("sessionId"))
        except Exception:  # health: allow BLE001 -- socket closed or dropped ends stream cleanly
            tab_closed.set()
        finally:
            for fut in pending.values():
                if not fut.done():
                    fut.set_exception(TabClosedError("CDP socket closed"))
            pending.clear()
            tab_closed.set()

    async def _sender() -> None:
        while not stop_event.is_set() and not tab_closed.is_set():
            get_task = asyncio.create_task(out_queue.get())
            stop_task = asyncio.create_task(stop_event.wait())
            closed_task = asyncio.create_task(tab_closed.wait())
            wait_set = {get_task, stop_task, closed_task}
            try:
                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in wait_set:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*wait_set, return_exceptions=True)
            if get_task not in done or get_task.cancelled():
                return
            kind, payload, cap_epoch = get_task.result()
            if kind == "meta":
                await on_meta(payload, cap_epoch)
            else:
                await on_frame(payload, cap_epoch)

    async with websockets.connect(
        cdp_url,
        open_timeout=8.0,
        max_size=32 * 1024 * 1024,
        **loopback_connect_kwargs(cdp_url),
    ) as ws:
        reader_task = asyncio.create_task(_reader(), name="browser-screen-cdp-reader")
        sender_task: Optional[asyncio.Task] = None
        wait_tasks: set[asyncio.Task] = set()
        try:
            try:
                attach = await cdp("Target.attachToTarget", {"targetId": target_id, "flatten": True})
            except RuntimeError as exc:
                raise TabClosedError(f"target {target_id} unavailable: {exc}") from exc
            sid = attach.get("sessionId")
            if not isinstance(sid, str) or not sid:
                raise TabClosedError(f"target {target_id} returned no sessionId")
            page_sid_box[0] = sid
            await cdp("Page.enable", session_id=sid)
            with contextlib.suppress(RuntimeError, TimeoutError):
                await cdp("Emulation.setFocusEmulationEnabled", {"enabled": True}, session_id=sid)
            with contextlib.suppress(RuntimeError, TimeoutError):
                await cdp("Target.setDiscoverTargets", {"discover": True})
            ready_ok, ready_epoch = await _current_capture_epoch()
            info_res = await cdp("Target.getTargetInfo", {"targetId": target_id})
            tinfo = info_res.get("targetInfo") or {}
            meta_state["url"] = str(tinfo.get("url") or "")
            meta_state["title"] = str(tinfo.get("title") or "")
            if ready_ok:
                await on_ready(
                    {"type": "ready", "target_id": target_id, "url": meta_state["url"], "title": meta_state["title"]},
                    ready_epoch,
                )

            sender_task = asyncio.create_task(_sender(), name="browser-screen-sender")
            await cdp(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": quality,
                    "maxWidth": max_width,
                    "maxHeight": max_height,
                    "everyNthFrame": 1,
                },
                session_id=sid,
            )
            # Immediate initial frame so a completely static page renders right away without waiting
            # for Chromium's next compositor repaint.
            with contextlib.suppress(RuntimeError, TimeoutError, ValueError):
                shot_ok, shot_epoch = await _current_capture_epoch()
                if shot_ok:
                    metrics = await cdp("Page.getLayoutMetrics", session_id=sid, timeout=_INITIAL_CAPTURE_TIMEOUT_S)
                    w, h, sx, sy = _extract_viewport_metrics(metrics)
                    scale = min(1.0, max_width / max(1.0, w), max_height / max(1.0, h))
                    shot = await cdp(
                        "Page.captureScreenshot",
                        {
                            "format": "jpeg",
                            "quality": quality,
                            "clip": {"x": sx, "y": sy, "width": w, "height": h, "scale": scale},
                        },
                        session_id=sid,
                        timeout=_INITIAL_CAPTURE_TIMEOUT_S,
                    )
                    after_ok, after_epoch = await _current_capture_epoch()
                    if after_ok and after_epoch == shot_epoch and isinstance(shot.get("data"), str) and shot["data"]:
                        _enqueue_out(
                            "frame",
                            encode_frame(base64.b64decode(shot["data"]), css_width=w, css_height=h, url=meta_state["url"], scroll_x=sx, scroll_y=sy),
                            shot_epoch,
                        )

            stop_wait = asyncio.create_task(stop_event.wait())
            closed_wait = asyncio.create_task(tab_closed.wait())
            wait_tasks = {stop_wait, closed_wait}
            done, rest = await asyncio.wait({sender_task, stop_wait, closed_wait, reader_task}, return_when=asyncio.FIRST_COMPLETED)
            for t in rest:
                t.cancel()
            await asyncio.gather(*rest, return_exceptions=True)
            for t in done:
                if not t.cancelled() and (exc := t.exception()) is not None:
                    raise exc
            if tab_closed.is_set() and not stop_event.is_set():
                raise TabClosedError("browser tab closed")
        finally:
            for t in wait_tasks:
                if not t.done():
                    t.cancel()
            if wait_tasks:
                await asyncio.gather(*wait_tasks, return_exceptions=True)
            if sender_task is not None and not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(BaseException):
                    await sender_task
            for t in list(ack_tasks):
                t.cancel()
            if ack_tasks:
                await asyncio.gather(*list(ack_tasks), return_exceptions=True)
            if page_sid_box[0] and not tab_closed.is_set():
                with contextlib.suppress(Exception):  # health: allow BLE001 -- best-effort cleanup on close
                    await cdp("Page.stopScreencast", session_id=page_sid_box[0], timeout=2.0)
                with contextlib.suppress(Exception):  # health: allow BLE001 -- best-effort cleanup on close
                    await cdp("Target.detachFromTarget", {"sessionId": page_sid_box[0]}, timeout=2.0)
            if not reader_task.done():
                reader_task.cancel()
                with contextlib.suppress(BaseException):
                    await reader_task
