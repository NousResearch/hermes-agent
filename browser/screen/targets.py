"""Resolve profile-owned CDP endpoints and attribute live pages to sessions."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from agent.proxy_bypass import loopback_connect_kwargs
from agent.redaction.cdp_path import redact_cdp_url
from browser import desktop_profile, launcher, launcher_holders, session_cdp
from browser.screen.activity import endpoint_id
from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)
_TARGETS_CDP_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class BrowserEndpoint:
    cdp_url: str
    backend: str  # "local" | "real_profile" | "cloud" | "cdp_override"
    resizable: bool
    driven_target_ids: frozenset[str]
    session_by_target: dict[str, str]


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


def _recorded_endpoint(path: Path, home_key: str, pinned: Optional[str]) -> Optional[str]:
    """Require the launcher's process identity AND the same DevTools browser launch."""
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict) or record.get("home_key") != home_key:
            return None
        if not launcher_holders.same_namespace(record) or not launcher._owner_alive(record):
            return None
        udd = record.get("user_data_dir")
        if record.get("ephemeral") is not (pinned is None) or (pinned and not launcher._same_profile(udd, pinned)):
            return None
        if not launcher._is_recorded_browser(record, home_key):
            return None
        endpoint = launcher._read_devtools_file(udd)
    except (OSError, ValueError):
        return None
    if not endpoint or endpoint[1] != record.get("devtools") or not 0 < endpoint[0] <= 65535:
        return None
    return f"ws://127.0.0.1:{endpoint[0]}{endpoint[1]}"


def _disk_chromium_endpoints(home_key: str) -> list[str]:
    """Only this home's throwaway launches and its pinned or Bot Desktop profile."""
    sources: list[tuple[Path, Optional[str]]] = [(launcher._records_dir(home_key), None)]
    if home_key == hermes_home_key():
        pinned = desktop_profile.profile_dir()
        if pinned.is_dir():
            root = launcher._shared_profiles_root()
            if launcher._is_private_dir(root):
                sources.append((root / launcher._profile_digest(str(pinned))[:32], str(pinned)))
    return [
        url
        for directory, profile in sources if launcher._is_private_dir(directory)
        for path in sorted(directory.glob("*.json"))
        if (url := _recorded_endpoint(path, home_key, profile))
    ]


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
            "driven_target_ids": set(),
            "session_by_target": {},
        }
        bucket[cdp_url] = entry
    elif authoritative and not entry["authoritative"]:
        entry["backend"] = backend
        entry["resizable"] = resizable
        entry["authoritative"] = True
    elif authoritative and entry["authoritative"]:
        # An override can point at the local desktop browser. Keep its desktop fence and
        # refuse resize whenever either source forbids it.
        entry["resizable"] &= resizable
        if backend == "real_profile" or (backend == "local" and entry["backend"] != "real_profile"):
            entry["backend"] = backend
    elif not entry["authoritative"] and not resizable:
        entry["resizable"] = False
        entry["backend"] = backend
    if owner_task_id:
        for tid in (owned_targets or set()) | ({driven_target} if driven_target else set()):
            previous = entry["session_by_target"].setdefault(tid, owner_task_id)
            if previous != owner_task_id:
                # Conflicting claims must stay ambiguous regardless of discovery order.
                entry["session_by_target"][tid] = ""
                entry["driven_target_ids"].discard(tid)
            elif tid == driven_target:
                entry["driven_target_ids"].add(tid)


def _endpoint_netloc(url: str) -> Optional[tuple[str, int]]:
    parsed = urlparse(url)
    if parsed.hostname and parsed.port:
        return (parsed.hostname.lower(), parsed.port)
    return None


# Only a matching input dispatch may reuse a recent successful HTTP discovery.
# Keep digests, never credentials or a cached ownership decision.
_override_checks: dict[str, tuple[float, str]] = {}
_override_lock = threading.Lock()


def _profile_override(home: str, observed_url: Optional[str]) -> str:
    generation = session_cdp.live_cdp_generation(home)
    raw = session_cdp.get_cdp_override_raw()
    now = time.monotonic()

    def fingerprint(url: str) -> str:
        return endpoint_id(json.dumps((generation, raw, url)))

    with _override_lock:
        if not raw:
            _override_checks.pop(home, None)
            return ""
        checked = _override_checks.get(home)
        if observed_url and checked and now < checked[0] and fingerprint(observed_url) == checked[1]:
            return observed_url
        # A delayed /json/version response must not overwrite a newer check.
        pending = _override_checks[home] = (now, "")
    resolved = session_cdp.resolve_cdp_override(raw)
    if generation != session_cdp.live_cdp_generation(home):
        return ""
    if raw != resolved and resolved.startswith(("ws://", "wss://")):
        if raw != session_cdp.get_cdp_override_raw():
            return ""
        source, target = urlparse(raw), urlparse(resolved)
        # Reuse only the same authority and an address unique to this Chromium launch.
        if (source.netloc == target.netloc and target.path.startswith("/devtools/browser/")
                and source.scheme.replace("http", "ws") == target.scheme):
            with _override_lock:
                if _override_checks.get(home) is pending:
                    _override_checks[home] = (now + 1.0, fingerprint(resolved))
    return resolved


def discover_profile_endpoints(home_key: Optional[str] = None, *,
                               observed_url: Optional[str] = None) -> list[BrowserEndpoint]:
    """Return every live streamable CDP endpoint belonging to *home_key* (current profile by default)."""
    from browser import session as bs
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
        if not item_home or hermes_home_key(item_home) != target_home:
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
        # Lifecycle cleanup also remembers inspected tabs. Only count creation and
        # execution evidence here. The supervisor pass below covers both kinds of session.
        owned = {t for t in (info.get("target_ids") or ()) if isinstance(t, str) and t}
        _merge_endpoint(
            bucket,
            cdp_url,
            backend=_backend_label(features),
            resizable=_is_resizable(info),
            authoritative=True,
            owner_task_id=owner or None,
            owned_targets=owned,
        )

    with SUPERVISOR_REGISTRY._lock:
        idle = {tid: saved for tid, saved in SUPERVISOR_REGISTRY._idle_tabs.items() if saved[0] == target_home}
        sup_items = [
            (tid, sup)
            for tid, sup in SUPERVISOR_REGISTRY._by_task.items()
            if SUPERVISOR_REGISTRY._home_by_task.get(tid) == target_home
        ]
    for tid, sup in sup_items:
        if not sup.cdp_url or _is_skipped(sup.cdp_url, tid):
            continue
        created, driven = sup.screen_targets()
        _merge_endpoint(
            bucket,
            sup.cdp_url,
            backend="cdp_override",
            resizable=False,
            authoritative=False,
            owner_task_id=tid,
            owned_targets=created,
            driven_target=driven,
        )

    # Override, config and credentials come from the bound profile, never a caller's other home.
    resolved = _profile_override(target_home, observed_url) if target_home == hermes_home_key() else ""
    if resolved and not _is_skipped(resolved):
        _merge_endpoint(bucket, resolved, backend="cdp_override", resizable=False, authoritative=True)
        for tid, saved in idle.items():
            if saved[1] == resolved and not _is_skipped(resolved, tid):
                _merge_endpoint(bucket, resolved, backend="cdp_override", resizable=False,
                                owner_task_id=tid, owned_targets=set(saved[4]), driven_target=saved[3])

    for ws_url in _disk_chromium_endpoints(target_home):
        if not _is_skipped(ws_url):
            _merge_endpoint(bucket, ws_url, backend="local", resizable=True, authoritative=True)

    return [
        BrowserEndpoint(
            cdp_url=url,
            backend=meta["backend"],
            resizable=meta["resizable"],
            driven_target_ids=frozenset(meta["driven_target_ids"]),
            session_by_target={k: v for k, v in meta["session_by_target"].items() if v},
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
        live = {info.get("targetId") for info in raw_targets}
        missing = {ep.session_by_target[tid] for tid in ep.driven_target_ids - live if tid in ep.session_by_target}
        for info in raw_targets:
            tid = str(info.get("targetId") or "")
            if not tid or tid in seen_targets:
                continue
            seen_targets.add(tid)
            tab_session = _target_session_owner(ep, tid)
            owned = bool(wanted and tab_session == wanted)
            driven = bool(tid in ep.driven_target_ids and (not wanted or tab_session == wanted))
            if only_owned and not owned:
                continue
            tabs.append(
                {
                    "target_id": tid,
                    "url": str(info.get("url") or ""),
                    "title": str(info.get("title") or ""),
                    "session_id": tab_session,
                    "owned": owned,
                    "driven": driven,
                    "execution_closed": tab_session in missing,
                    "resizable": ep.resizable,
                    "backend": ep.backend,
                }
            )
    return running, tabs


def lookup_endpoint(cdp_url: str, target_id: str, session_id: Optional[str]) -> Optional[BrowserEndpoint]:
    """Recheck the observed browser and owner before dispatch. The CDP command itself attaches
    to this exact target, so keyboard input need not open another socket to enumerate pages."""
    return next((ep for ep in discover_profile_endpoints(observed_url=cdp_url)
                 if ep.cdp_url == cdp_url and ep.session_by_target.get(target_id) == session_id), None)


def resolve_target(
    target_id: str,
    *,
    home_key: Optional[str] = None,
    endpoint_url: Optional[str] = None,
) -> Optional[tuple[BrowserEndpoint, dict[str, Any]]]:
    """Find the live endpoint and target info dict for *target_id* in this profile, or None."""
    wanted = (target_id or "").strip()
    if not wanted:
        return None
    for ep in discover_profile_endpoints(home_key):
        if endpoint_url is not None and ep.cdp_url != endpoint_url:
            continue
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
