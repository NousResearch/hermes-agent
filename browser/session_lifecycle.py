"""Browser session lifecycle: inactivity janitor, orphan reap, per-session teardown, ``cleanup_*`` entry
points and the atexit sweep.

Teardown per session kind (CDP supervisor stopped first, so our WebSocket closes before the endpoint):
cloud → ``provider.close_session``; Lightpanda → ``stop_lightpanda``; launcher Chromium → ``stop_browser``
(a shared persistent profile only once no other session uses it); sandbox → SIGTERM inside the sandbox
once no other session uses it;
real profile → shared per profile home, terminated at exit / on that profile's consent-off; CDP override → nothing (the user's browser).
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from agent.proxy_bypass import loopback_connect_kwargs
from browser import session_cdp as _session_cdp
from browser.supervisor import SUPERVISOR_REGISTRY
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tools import browser_harness_dirs

logger = logging.getLogger(__name__)

# Backstop limits for page targets on a shared browser (sandbox, persistent user_data_dir, real profile).
MAX_SHARED_BROWSER_TABS = 20
SHARED_TAB_IDLE_TIMEOUT_S = 1800.0
_TAB_CDP_TIMEOUT_S = 3.0

_tab_state_lock = threading.Lock()
_shared_tab_activity: dict[str, dict[str, float]] = {}  # launcher_key -> {hermes_target_id: last_active_monotonic}
_session_targets: dict[str, set[str]] = {}  # cache_key -> page target_ids attributed to this session
_hermes_created_tabs: dict[str, set[str]] = {}  # launcher_key -> page target_ids positively created by Hermes
_browser_prune_locks: dict[str, threading.Lock] = {}  # cdp_url/launcher_key -> per-browser CDP prune lock


def _browser_prune_lock(key: str) -> threading.Lock:
    with _tab_state_lock:
        return _browser_prune_locks.setdefault(key, threading.Lock())


def record_session_created_targets(cache_key: str, target_ids: Iterable[str], *,
                                   launcher_key: Optional[str] = None,
                                   cdp_url: str = "") -> None:
    """Attribute Hermes-created page target IDs to ``cache_key`` and its shared browser."""
    tids = {tid for tid in target_ids if isinstance(tid, str) and tid}
    if not tids:
        return
    lk = launcher_key or ""
    if not lk:
        bs = _bs()
        with bs._cleanup_lock:
            info = bs._active_sessions.get(cache_key)
            if info:
                lk = str(info.get("launcher_key") or "")
            elif cdp_url:
                for active in bs._active_sessions.values():
                    if active.get("cdp_url") == cdp_url and active.get("launcher_key"):
                        lk = str(active["launcher_key"])
                        break
    if not lk:
        return  # no shared browser to clean up (cloud, Lightpanda, /browser connect): track nothing
    now = time.monotonic()
    with _tab_state_lock:
        _session_targets.setdefault(cache_key, set()).update(tids)
        _hermes_created_tabs.setdefault(lk, set()).update(tids)
        activity = _shared_tab_activity.setdefault(lk, {})
        for tid in tids:
            activity[tid] = now


def _bs():
    from browser import session as browser_session
    return browser_session


def _session_expiry_timestamp(session_info: dict[str, Any]) -> Optional[float]:
    """Provider-authoritative expiry as epoch seconds; None when absent or malformed."""
    value = session_info.get("expires_at")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith(("Z", "z")):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        logger.warning("Ignoring invalid cloud browser session expiry timestamp")
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def session_has_expired(session_info: dict[str, Any], *, now: Optional[float] = None) -> bool:
    """Whether a cached session crossed its provider deadline."""
    expires_at = _session_expiry_timestamp(session_info)
    return expires_at is not None and (time.time() if now is None else now) >= expires_at


def _best_effort(label: str, fn) -> None:
    """Run ``fn()``; log and swallow any exception — teardown must never abort."""
    try:
        fn()
    except Exception as e:  # health: allow BLE001 -- teardown boundary: one failure must not stop the rest
        logger.debug("%s failed: %s", label, e)


def update_session_activity(cache_key: str) -> None:
    """Touch the activity timestamp and record the owning Hermes home on first sight (#86402)."""
    bs = _bs()
    with bs._cleanup_lock:
        bs._session_last_activity[cache_key] = time.time()
        bs._session_owner_homes.setdefault(cache_key, str(get_hermes_home()))


@contextlib.contextmanager
def pin_session_activity(cache_key: str):
    """Hold ``cache_key`` (and every session record it owns: ``<task>@<home>`` / ``<task>::local`` /
    ``<task>::rp``) out of the idle reaper while a prompt blocks on the user (ref-counted, so nested pins
    release only on the last exit). The clock restarts on exit: genuine idle expiry resumes from when the
    prompt finished, never from when it began."""
    bs = _bs()
    with bs._cleanup_lock:
        bs._pinned_activity_tasks[cache_key] = bs._pinned_activity_tasks.get(cache_key, 0) + 1
    try:
        yield
    finally:
        with bs._cleanup_lock:
            # Refresh BEFORE the pin lifts, in the same critical section: a sweep between the refresh and
            # the unpin would see a just-finished prompt as stale and reap it. Only keys already tracked are
            # refreshed: a sessionless route (``bu-named-kept``, a Desktop preview prompt) never registered
            # activity, and planting a record here would make the janitor treat it as a live session.
            now = time.time()
            for tracked_key in list(bs._session_last_activity):
                if tracked_key == cache_key or bs.owner_task_id(tracked_key) == cache_key:
                    bs._session_last_activity[tracked_key] = now
            remaining = bs._pinned_activity_tasks.get(cache_key, 0) - 1
            if remaining > 0:
                bs._pinned_activity_tasks[cache_key] = remaining
            else:
                bs._pinned_activity_tasks.pop(cache_key, None)


@contextlib.contextmanager
def _session_owner_scope(cache_key: Optional[str], *, home: Optional[str] = None):
    """Run under the Hermes home + secret scope owning ``cache_key``'s session (no-op when unrecorded), or
    ``home``'s when ``cache_key`` is None (a daemon's own profile); the janitor is process-global, so each
    teardown re-enters ITS profile, never ``os.environ``."""
    owner_home = home if cache_key is None else _bs()._session_owner_homes.get(cache_key)
    if owner_home is None:
        yield
        return
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_cli.env_loader import hydrate_profile_secret_sources
    home_token = set_hermes_home_override(owner_home)
    try:
        hydrate_profile_secret_sources(Path(owner_home))
        secret_token = set_secret_scope(build_profile_secret_scope(Path(owner_home)), profile_home=owner_home)
        try:
            yield
        finally:
            reset_secret_scope(secret_token)
    finally:
        reset_hermes_home_override(home_token)


def _forget_session_tracking(cache_key: str, *, activity: bool = True, session: bool = False) -> None:
    bs = _bs()
    with bs._cleanup_lock:
        if session:
            bs._active_sessions.pop(cache_key, None)
        if activity:
            bs._session_last_activity.pop(cache_key, None)
        bs._session_owner_homes.pop(cache_key, None)
        bs._cleanup_failures.pop(cache_key, None)


# ── Teardown ─────────────────────────────────────────────────────────────────────────────────────────

def _launcher_key_in_use(launcher_key: str, session_info: dict[str, Any]) -> bool:
    bs = _bs()
    with bs._cleanup_lock:
        return any(info is not session_info and info.get("launcher_key") == launcher_key
                   for info in bs._active_sessions.values())


def _close_cloud_session(session_info: dict[str, Any]) -> None:
    bb_session_id = session_info.get("bb_session_id")
    if not bb_session_id:
        return
    from browser.session_cloud import get_cloud_provider
    provider = get_cloud_provider()
    if provider is None:
        return
    try:
        provider.close_session(bb_session_id)
    except Exception as e:  # health: allow BLE001 -- a provider error must never abort the rest of the teardown
        logger.warning("Could not close cloud browser session: %s", e)


def _named_daemon_name(cache_key: str) -> Optional[str]:
    """``BU_NAME`` of a named ``browser_exec`` session key (``bu-named-<name>[@<home>][::local]``), else None."""
    bs = _bs()
    sidecar = bs.is_local_sidecar_key(cache_key)
    base = cache_key[:-len(bs.LOCAL_SUFFIX)] if sidecar else cache_key.removesuffix(bs.REAL_PROFILE_SUFFIX)
    stem = base.rsplit("@", 1)[0] if "@" in base else base
    if not stem.startswith("bu-named-"):
        return None
    raw = stem[len("bu-named-"):]
    return browser_harness_dirs.sidecar_daemon_name(raw) if sidecar else raw


def _bu_cli():
    from tools import browser_use_cli as bu_cli  # health: allow PLC0415 -- top-level import registers tools on global registry
    return bu_cli


def _daemons_for_session(cache_key: str, session_info: dict[str, Any], *,
                         exclusive: bool = False) -> list[tuple[str, ...]]:
    """Harness daemons of named session ``cache_key`` (empty for unnamed sessions). ``exclusive`` also
    returns none while another live record (e.g. the cloud route beside its ``::rp`` one) drives that BU_NAME."""
    name = _named_daemon_name(cache_key)
    if not name:
        return []
    if exclusive:
        with _bs()._cleanup_lock:
            if _daemon_name_shared(cache_key, session_info):
                return []
    return _bu_cli().named_harness_daemons(name, session_info.get("home_key"))


def _daemon_name_shared(cache_key: str, session_info: dict[str, Any]) -> bool:
    """Whether another live record maps to ``cache_key``'s daemon name and home; hold ``_cleanup_lock``."""
    name, home = _named_daemon_name(cache_key), session_info.get("home_key")
    return any(k != cache_key and _named_daemon_name(k) == name and info.get("home_key") in (None, "", home)
               for k, info in _bs()._active_sessions.items())


def _daemon_current_targets(daemons: list[tuple[str, ...]]) -> set[str]:
    if not daemons:
        return set()
    targets: set[str] = set()
    for daemon in daemons:
        for owner in _bu_cli().driven_daemon_owners(daemon):
            env = browser_harness_dirs.daemon_env({"BH_OWNER": owner}, daemon)
            if tid := browser_harness_dirs.harness_current_target(env, timeout=1.0):
                targets.add(tid)
    return targets


def _stop_session_daemons(cache_key: str, session_info: dict[str, Any], daemons: list[tuple[str, ...]]) -> bool:
    """Stop ``daemons`` unless a sibling record published for the same daemon meanwhile; the check and
    untracking share ``_cleanup_lock`` with ``_publish`` (lock order: ``_cleanup_lock`` then the daemon lock)."""
    if not daemons:
        return False
    with _bs()._cleanup_lock:  # a record (re)published under this key still drives it (race loser, new call)
        live = cache_key in _bs()._active_sessions or _daemon_name_shared(cache_key, session_info)
        claimed = [] if live else _bu_cli().forget_driven_daemons(daemons)
    if claimed:
        _best_effort("Harness daemon stop", lambda: _bu_cli().stop_released_daemons(claimed))
    return bool(claimed)


def _supervisor_driven_target(cache_key: str, session_info: dict[str, Any], *,
                              allow_owner_lookup: bool = True) -> Optional[str]:
    sup = SUPERVISOR_REGISTRY.get(cache_key)
    if sup is None and allow_owner_lookup:
        owner = session_info.get("owner_task_id") or _bs().owner_task_id(cache_key)
        if owner and owner != cache_key:
            sup = SUPERVISOR_REGISTRY.get(owner)
    target = getattr(sup, "_driven_target_id", None) if sup is not None else None
    return target if isinstance(target, str) and target else None


def _remember_supervisor_target(cache_key: str, session_info: dict[str, Any]) -> None:
    """Capture ``cache_key``'s supervisor-driven target before ``stop_cdp_supervisor`` tears it down."""
    if not session_info.get("launcher_key"):
        return
    bs = _bs()
    owner = session_info.get("owner_task_id") or bs.owner_task_id(cache_key)
    with bs._cleanup_lock:
        owner_shared = any(
            k != cache_key and (info.get("owner_task_id") or bs.owner_task_id(k)) == owner
            for k, info in bs._active_sessions.items()
        )
    tid = _supervisor_driven_target(cache_key, session_info, allow_owner_lookup=not owner_shared)
    if tid:
        with _tab_state_lock:  # a driven pre-existing (human) page is never ours to close
            if tid in _hermes_created_tabs.get(session_info["launcher_key"], ()):
                _session_targets.setdefault(cache_key, set()).add(tid)


def _live_session_targets(cache_key: str, session_info: dict[str, Any]) -> set[str]:
    targets = _daemon_current_targets(_daemons_for_session(cache_key, session_info))
    if tid := _supervisor_driven_target(cache_key, session_info):
        targets.add(tid)
    return targets


def _cdp_rpc(ws, msg_id: int, method: str, params: Optional[dict[str, Any]] = None, *,
             deadline: Optional[float] = None) -> dict[str, Any]:
    rpc_deadline = (time.monotonic() + _TAB_CDP_TIMEOUT_S) if deadline is None else deadline
    if rpc_deadline - time.monotonic() <= 0:
        raise TimeoutError(f"{method} timed out")
    ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while (remaining := rpc_deadline - time.monotonic()) > 0:
        msg = json.loads(ws.recv(timeout=remaining))
        if msg.get("id") == msg_id:
            if "error" in msg:
                raise RuntimeError(f"{method} failed: {msg['error']}")
            return msg.get("result") or {}
    raise TimeoutError(f"{method} timed out")


def _active_launcher_sessions(launcher_key: str) -> tuple[list[str], set[str]]:
    """Live session keys on ``launcher_key`` and their explicit ``target_ids``, read now (not at teardown start)."""
    if not launcher_key:
        return [], set()
    bs = _bs()
    with bs._cleanup_lock:
        active = [(k, info) for k, info in bs._active_sessions.items() if info.get("launcher_key") == launcher_key]
    explicit: set[str] = set()
    for _, info in active:
        explicit.update(_session_explicit_targets(info))
    return [k for k, _ in active], explicit


def _sync_shared_tab_activity(launcher_key: str, pages: list[str], protected: set[str], now: float, *,
                              active_keys: Iterable[str] = ()) -> tuple[dict[str, float], set[str], set[str]]:
    """Prune vanished tabs and track idle timestamps ONLY for positively identified Hermes-created tabs;
    live sessions' ``_session_targets`` merge into the protected set under the same lock, so a tab a sibling
    created after the caller's snapshot is never evicted."""
    page_set = set(pages)
    with _tab_state_lock:
        live_protected = set(protected)
        for key in active_keys:
            live_protected.update(_session_targets.get(key, ()))
        created = _hermes_created_tabs.get(launcher_key)
        if created is not None:
            created.intersection_update(page_set)
            if not created:
                _hermes_created_tabs.pop(launcher_key, None)
                created = None
        hermes_pages = set(created) if created else set()
        activity = _shared_tab_activity.setdefault(launcher_key, {})
        for tid in list(activity):
            if tid not in page_set or tid not in hermes_pages:
                activity.pop(tid, None)
        for tid in pages:
            if tid not in hermes_pages:
                continue
            if tid in live_protected:
                activity[tid] = now
            else:
                activity.setdefault(tid, now)
        if not activity:
            _shared_tab_activity.pop(launcher_key, None)
        return dict(activity), hermes_pages, live_protected


def _select_tabs_to_close(pages: list[str], ages: dict[str, float], now: float, *,
                          close_ids: set[str], protected_ids: set[str],
                          evictable_ids: set[str],
                          max_tabs: int, idle_timeout_s: float) -> list[str]:
    """Pick page targets to close on a shared browser: ended session's tabs, plus idle or excess
    tabs strictly from positively identified Hermes-created ``evictable_ids``, always preserving
    ``protected_ids`` and at least one page."""
    if len(pages) <= 1:
        return []
    remaining = list(pages)
    to_close: list[str] = []

    def _mark(tid: str) -> bool:
        if len(remaining) <= 1 or tid in protected_ids:
            return False
        to_close.append(tid)
        remaining.remove(tid)
        return True

    for tid in list(remaining):
        if tid in close_ids:
            _mark(tid)
    if idle_timeout_s > 0:
        for tid in list(remaining):
            if tid in evictable_ids and now - ages.get(tid, now) >= idle_timeout_s:
                _mark(tid)
    if max_tabs > 0 and len(remaining) > max_tabs:
        evictable = sorted(
            (tid for tid in remaining if tid in evictable_ids and tid not in protected_ids),
            key=lambda tid: ages.get(tid, now),
        )
        for tid in evictable:
            if len(remaining) <= max_tabs or not _mark(tid):
                break
    return to_close


def _close_targets(ws, launcher_key: str, target_ids: list[str], *, deadline: float) -> int:
    from websockets.exceptions import WebSocketException  # health: allow PLC0415 -- ~22ms startup cost; only used on shared-browser tab cleanup

    closed = 0
    for msg_id, tid in enumerate(target_ids, start=2):
        if time.monotonic() >= deadline:
            logger.debug("Shared browser tab close budget exhausted (%d/%d closed)", closed, len(target_ids))
            break
        try:
            _cdp_rpc(ws, msg_id, "Target.closeTarget", {"targetId": tid}, deadline=deadline)
            closed += 1
            with _tab_state_lock:
                (_shared_tab_activity.get(launcher_key) or {}).pop(tid, None)
                (_hermes_created_tabs.get(launcher_key) or set()).discard(tid)
        except (TimeoutError, OSError, WebSocketException) as exc:
            logger.debug("Aborting shared browser tab close after %s on %s: %s", type(exc).__name__, tid, exc)
            break
        except RuntimeError as exc:
            logger.debug("Could not close shared browser tab %s: %s", tid, exc)
    return closed


def _prune_shared_browser_tabs(launcher_key: str, cdp_url: str, *,
                               close_ids: Optional[set[str]] = None,
                               protected_ids: Optional[set[str]] = None) -> int:
    """List page targets on a shared browser over one CDP socket and close owned/idle/excess
    Hermes-created tabs, serialized per browser endpoint within one bounded wall-clock deadline."""
    if not cdp_url or not cdp_url.startswith(("ws://", "wss://")):
        return 0
    close_set = set(close_ids) if close_ids else set()
    with _tab_state_lock:
        has_hermes_tabs = bool(_hermes_created_tabs.get(launcher_key))
    if not close_set and not has_hermes_tabs:
        return 0
    from websockets.exceptions import WebSocketException  # health: allow PLC0415 -- ~22ms startup cost; only used on shared-browser tab cleanup
    from websockets.sync.client import connect  # health: allow PLC0415 -- ~22ms startup cost; only used on shared-browser tab cleanup

    protected = protected_ids or set()
    with _browser_prune_lock(cdp_url):
        deadline = time.monotonic() + _TAB_CDP_TIMEOUT_S
        open_timeout = max(0.1, min(2.0, deadline - time.monotonic()))
        try:
            with connect(cdp_url, open_timeout=open_timeout, close_timeout=0.5, max_size=None,
                         **loopback_connect_kwargs(cdp_url)) as ws:
                infos = _cdp_rpc(ws, 1, "Target.getTargets", deadline=deadline).get("targetInfos") or []
                pages = [t["targetId"] for t in infos if t.get("type") == "page" and t.get("targetId")]
                now = time.monotonic()
                active_keys, explicit_protected = _active_launcher_sessions(launcher_key)
                ages, evictable_ids, live_protected = _sync_shared_tab_activity(
                    launcher_key, pages, protected | explicit_protected, now, active_keys=active_keys)
                to_close = _select_tabs_to_close(
                    pages, ages, now, close_ids=close_set, protected_ids=live_protected,
                    evictable_ids=evictable_ids,
                    max_tabs=MAX_SHARED_BROWSER_TABS, idle_timeout_s=SHARED_TAB_IDLE_TIMEOUT_S,
                )
                return _close_targets(ws, launcher_key, to_close, deadline=deadline)
        except (OSError, TimeoutError, ValueError, RuntimeError, WebSocketException) as exc:
            logger.debug("Shared browser tab cleanup skipped for %s: %s", launcher_key, exc)
            return 0


def _forget_shared_browser_tabs(cache_key: str, launcher_key: str) -> None:
    with _tab_state_lock:
        _session_targets.pop(cache_key, None)
        _shared_tab_activity.pop(launcher_key, None)
        _hermes_created_tabs.pop(launcher_key, None)


# ── browser_exec tab ownership on harness-daemon browsers ───────────────────────────────────────────
# CDP overrides, BU_CDP_*, and BU_AUTOSPAWN local-Chrome discovery attach a harness daemon to a browser
# Hermes does not own and publish no launcher_key session record, so record_session_created_targets()
# drops their created target IDs and neither per-turn cleanup nor the tab sweep closes them. Named
# daemon shutdown also closes only its single dedicated tab, leaving extra new_tab() pages behind.
# Track positively created target IDs per (daemon_identity, owner) — for unnamed calls after #178300,
# owner is the per-conversation BH_OWNER hash — and close them through the daemon's own CDP bridge
# once that owner is idle past its profile's inactivity timeout, or when this process exits.
# Only target IDs created during browser_exec calls are ever closed; pre-existing pages are untouched.

_exec_owned_tabs: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
_exec_owned_lock = threading.Lock()
_exec_atexit_registered = False
_EXEC_CLOSE_BUDGET_S = 15.0


def _exec_entry(key: tuple[tuple[str, ...], str], home: str = "", bot_desktop: bool = False) -> dict[str, Any]:
    entry = _exec_owned_tabs.get(key)
    if entry is None:
        entry = {"targets": set(), "in_flight": 0, "last_used": time.time(), "home": home,
                 "bot_desktop": bool(bot_desktop), "pid": os.getpid()}
        _exec_owned_tabs[key] = entry
    return entry


def _ensure_exec_atexit() -> None:
    global _exec_atexit_registered
    with _exec_owned_lock:
        if _exec_atexit_registered:
            return
        _exec_atexit_registered = True
    atexit.register(close_exec_owned_tabs_on_exit)


def enter_exec_call(daemon: tuple[str, ...], owner: str, *, home: str, bot_desktop: bool = False) -> tuple:
    """Register an in-flight ``browser_exec`` call on ``(daemon, owner)`` so its tabs stay protected
    while the call runs, and return the key to pass back to ``exit_exec_call``."""
    key = (tuple(daemon), owner or "default")
    with _exec_owned_lock:
        entry = _exec_entry(key, home, bot_desktop)
        entry["in_flight"] += 1
        entry["last_used"] = time.time()
        entry["home"] = home or entry["home"]
        entry["bot_desktop"] = bool(entry["bot_desktop"] or bot_desktop)
        entry["pid"] = os.getpid()
    return key


def exit_exec_call(key: tuple[tuple[str, ...], str], target_ids: Iterable[str] = ()) -> None:
    """Release one call's in-flight hold on ``key`` and fold in its created ``target_ids``. The idle
    clock starts when the call ends, never when it began (a long-running call is not an idle tab).
    Drops the entry if no tab was ever recorded so tab-less calls leave no husk behind."""
    tids = {t for t in target_ids if isinstance(t, str) and t}
    with _exec_owned_lock:
        entry = _exec_entry(key)
        entry["in_flight"] = max(0, entry["in_flight"] - 1)
        entry["last_used"] = time.time()
        entry["targets"].update(tids)
        entry["pid"] = os.getpid()
        keep = bool(entry["targets"])
        if not keep and entry["in_flight"] == 0:
            _exec_owned_tabs.pop(key, None)
    if tids:
        _ensure_exec_atexit()
        start_cleanup_thread()


def _exec_timeouts(homes: Iterable[str]) -> dict[str, Optional[float]]:
    """Each profile home's ``inactivity_timeout`` (``None`` where its scope or config is unavailable)."""
    bs = _bs()
    out: dict[str, Optional[float]] = {}
    for home in homes:
        try:
            with _session_owner_scope(None, home=home or None):
                out[home] = float(bs._get_session_inactivity_timeout())
        except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- unavailable owner config keeps that profile's tabs
            out[home] = None
    return out


def _exec_human_holds(home: str) -> bool:
    try:
        with _session_owner_scope(None, home=home or None):
            return _bs().human_holds_shared_browser({"features": {"local": True}})
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- fail closed when the human lease state cannot be read
        return True  # fail closed: a profile we cannot inspect keeps its tabs


def _exec_idle_verdict(entry: dict[str, Any], idle_s: Optional[float], now: float) -> bool:
    if idle_s is None or entry["in_flight"] > 0 or now - entry["last_used"] <= idle_s:
        return False
    if entry["bot_desktop"] and _exec_human_holds(str(entry.get("home") or "")):
        return False
    return True


def _exec_eligible_entries(snapshot: list[tuple[tuple, dict]], now: float) -> tuple[list[tuple], set[str]]:
    """``(eligible_keys, protected_ids)``: keys idle past their own profile's timeout, and the tab IDs
    protected from closing because a non-idle / in-flight entry or live session still owns them."""
    timeouts = _exec_timeouts({str(e.get("home") or "") for _k, e in snapshot})
    candidates: list[tuple] = []
    protected: set[str] = set()
    for key, entry in snapshot:
        if _exec_idle_verdict(entry, timeouts.get(str(entry.get("home") or "")), now):
            candidates.append(key)
        else:
            protected.update(entry["targets"])
    bs = _bs()
    with bs._cleanup_lock:
        for info in bs._active_sessions.values():
            protected.update(_session_explicit_targets(info))
    return candidates, protected


def _close_exec_targets_for(daemon: tuple[str, ...], owner: str, target_ids: set[str], *, budget_s: float) -> Optional[set[str]]:
    if not target_ids:
        return set()
    env = browser_harness_dirs.daemon_env({"BH_OWNER": owner}, daemon)
    return browser_harness_dirs.close_daemon_targets(env, target_ids, timeout=budget_s)


def _record_exec_close_result(key: tuple, live: dict[str, Any], closed: Optional[set[str]], now: float) -> None:
    """Apply one close pass to the live entry (if still current): remove verified-closed IDs, keep
    unconfirmed ones for a later sweep, and drop long-unreachable husks once they are clearly stale."""
    if closed is not None:
        live["targets"].difference_update(closed)
    if not live["targets"] and live["in_flight"] == 0:
        _exec_owned_tabs.pop(key, None)
        return
    if (closed is None or not closed) and live["in_flight"] == 0:
        home = str(live.get("home") or "")
        idle_s = _exec_timeouts({home}).get(home)
        if idle_s is not None and now - live["last_used"] > max(idle_s * 10, 3600.0):
            _exec_owned_tabs.pop(key, None)


def cleanup_idle_exec_tabs(now: Optional[float] = None) -> int:
    """Close browser_exec-created tabs idle past their profile's ``inactivity_timeout`` on harness-daemon
    browsers, protecting tabs of other live/in-flight conversations. Returns tabs confirmed closed."""
    now = time.time() if now is None else now
    with _exec_owned_lock:
        snapshot = [(k, dict(e, targets=set(e["targets"]))) for k, e in _exec_owned_tabs.items()]
    if not snapshot:
        return 0
    keys, protected = _exec_eligible_entries(snapshot, now)
    by_key = dict(snapshot)
    deadline = time.monotonic() + _EXEC_CLOSE_BUDGET_S
    closed_total = 0
    for key in keys:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        entry = by_key[key]
        closed = _close_exec_targets_for(key[0], key[1], entry["targets"] - protected,
                                         budget_s=min(4.0, remaining))
        with _exec_owned_lock:
            live = _exec_owned_tabs.get(key)
            if live is None:
                continue
            before = set(live["targets"])
            _record_exec_close_result(key, live, closed, now)
            if closed:
                closed_total += len(before & closed)
    if closed_total:
        logger.info("Closed %d idle browser_exec tab(s) on shared browser(s)", closed_total)
    return closed_total


def close_exec_owned_tabs_on_exit() -> int:
    """Close this process's browser_exec-created tabs on shared browsers at process exit (atexit), so a
    short-lived worker or subagent never leaves its tabs behind on a persistent browser — including
    tabs from a call still marked in-flight as the interpreter shuts down. Entries recorded under
    another PID (parent state seen after ``fork()``) are never touched by the child. Never raises."""
    me = os.getpid()
    try:
        with _exec_owned_lock:
            snapshot = [(k, set(e["targets"])) for k, e in _exec_owned_tabs.items()
                        if e.get("pid") == me and e["targets"]]
        deadline = time.monotonic() + 5.0
        closed_total = 0
        for key, targets in snapshot:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            closed = _close_exec_targets_for(key[0], key[1], targets, budget_s=min(1.5, remaining)) or set()
            closed_total += len(closed)
        return closed_total
    except Exception:  # health: allow BLE001 -- atexit teardown must never raise into interpreter shutdown
        logger.debug("browser_exec exit tab cleanup skipped", exc_info=True)
        return 0


def _session_explicit_targets(session_info: dict[str, Any]) -> set[str]:
    return {tid for tid in (session_info.get("target_ids") or ()) if isinstance(tid, str) and tid}


def _release_shared_session_tabs(cache_key: str, session_info: dict[str, Any]) -> None:
    """Close tabs attributed to ``cache_key`` (and enforce shared-browser tab limits on unowned
    Hermes-created tabs) when the shared browser stays alive after this session tears down."""
    bs = _bs()
    launcher_key = str(session_info.get("launcher_key") or "")
    with bs._cleanup_lock:
        if cache_key in bs._active_sessions:
            return  # unpublished race loser; the live winner still owns cache_key
        siblings = [(k, info) for k, info in bs._active_sessions.items()
                    if info is not session_info and info.get("launcher_key") == launcher_key]
    with _tab_state_lock:
        close_ids = set(_session_targets.pop(cache_key, set()))
        other_owned = {tid for k, _ in siblings for tid in _session_targets.get(k, ())}
    close_ids.update(_session_explicit_targets(session_info))
    driven = set()
    if sup_tid := _supervisor_driven_target(cache_key, session_info, allow_owner_lookup=not siblings):
        driven.add(sup_tid)
    for _, info in siblings:
        other_owned.update(_session_explicit_targets(info))
    if bs.human_holds_shared_browser(session_info):
        return
    daemons = _daemons_for_session(cache_key, session_info, exclusive=True)
    current = _daemon_current_targets(daemons)
    if _stop_session_daemons(cache_key, session_info, daemons):
        driven.update(current)
    with _tab_state_lock:  # a driven tab closes only if Hermes created it, never a pre-existing (human) page
        close_ids.update(driven & _hermes_created_tabs.get(launcher_key, set()))
    other_owned.update(tid for k, info in siblings for tid in _live_session_targets(k, info))
    to_close = close_ids - other_owned
    if to_close and launcher_key:
        with _tab_state_lock:
            _hermes_created_tabs.setdefault(launcher_key, set()).update(to_close)
    closed = _prune_shared_browser_tabs(
        launcher_key, str(session_info.get("cdp_url") or ""),
        close_ids=to_close, protected_ids=other_owned,
    )
    if closed:
        logger.info("Closed %d tab(s) on shared browser %s for ended session %s", closed, launcher_key, cache_key)


def _human_holds_in_scope(cache_key: str, session_info: dict[str, Any]) -> bool:
    with _session_owner_scope(cache_key):
        return _bs().human_holds_shared_browser(session_info)


def _sweep_shared_browser_tabs() -> None:
    """Prune idle/excess unowned Hermes-created tabs on active shared browsers, protecting all
    tabs owned or driven by any live session and leaving external/human tabs untouched."""
    bs = _bs()
    with bs._cleanup_lock:
        by_launcher: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for key, info in bs._active_sessions.items():
            if lk := info.get("launcher_key"):
                by_launcher.setdefault(lk, []).append((key, info))
    for launcher_key, entries in by_launcher.items():
        if len(entries) == 1 and not (entries[0][1].get("shared_profile")
                                      or (entries[0][1].get("features") or {}).get("real_profile")):
            continue
        cdp_url = str(entries[0][1].get("cdp_url") or "")
        if not cdp_url or any(_human_holds_in_scope(k, info) for k, info in entries):
            continue
        with _tab_state_lock:
            protected = {tid for key, _ in entries for tid in _session_targets.get(key, ())}
        for key, info in entries:
            protected.update(_session_explicit_targets(info))
            protected.update(_live_session_targets(key, info))
        _prune_shared_browser_tabs(launcher_key, cdp_url, protected_ids=protected)


def release_session_backend(cache_key: str, session_info: dict[str, Any]) -> None:
    """Release ``session_info``'s browser BY OBJECT (an unpublished session releases through this alone)."""
    _close_cloud_session(session_info)
    features = session_info.get("features") or {}
    if features.get("lightpanda"):
        from browser.lightpanda import stop_lightpanda
        stop_lightpanda(session_info.get("session_name", ""))
    launcher_key = session_info.get("launcher_key")
    if launcher_key and (_launcher_key_in_use(launcher_key, session_info) or features.get("real_profile")):
        _release_shared_session_tabs(cache_key, session_info)
        return  # shared browser stays up: close this session's tabs (and daemon) and enforce tab cap
    # The browser goes away with this record; a named session's harness daemon detaches with no idle
    # exit and would outlive it in a long-lived owner (#121095).
    _stop_session_daemons(cache_key, session_info, _daemons_for_session(cache_key, session_info, exclusive=True))
    if not launcher_key:
        return
    _forget_shared_browser_tabs(cache_key, launcher_key)
    if features.get("sandbox"):
        from browser.session_sandbox import stop_sandbox_browser
        stop_sandbox_browser(session_info)
    else:
        from browser.launcher import stop_browser
        stop_browser(launcher_key)


def cleanup_single_session(cache_key: str) -> None:
    """Tear down one session by its exact key."""
    bs = _bs()
    with bs._cleanup_lock:
        existing = bs._active_sessions.get(cache_key)
    if existing:
        _remember_supervisor_target(cache_key, existing)
    _session_cdp.stop_cdp_supervisor(cache_key)  # close our WebSocket BEFORE the backend tears the endpoint down
    with bs._cleanup_lock:
        session_info = bs._active_sessions.pop(cache_key, None)
    _forget_session_tracking(cache_key)
    if session_info:
        release_session_backend(cache_key, session_info)
        logger.debug("Closed browser session %s", cache_key)


def cleanup_browser(task_id: Optional[str] = None) -> None:
    """Close the sessions serving ``task_id``: its exact key, its hybrid ``::local`` sidecar, and the
    served-profile-tagged keys browser_exec builds for it (``<task>@<home>``). Per-turn cleanup calls this
    with the bare task id."""
    task = task_id or "default"
    bs = _bs()
    with bs._cleanup_lock:
        if bs.is_local_sidecar_key(task):
            keys = [task] if task in bs._active_sessions else []
        else:
            keys = [key for key in bs._active_sessions if key == task or bs.owner_task_id(key) == task]
    for key in keys:
        cleanup_single_session(key)
    # browser_vault/browser_cdp/browser_dialog attach a supervisor straight to the configured CDP
    # endpoint without a session record: stop it by task id too, or it outlives the turn.
    _session_cdp.stop_cdp_supervisor(task)
    # The session may have lived under an owned key (<task>@<home> / <task>::local): the bare task id's
    # activity/home tracking is not the key's, so cleanup_single_session never drops it.
    if task not in keys:
        _forget_session_tracking(task)


def defer_browser_cleanup(task_id: str, *, headed: bool) -> bool:
    """Whether this turn must leave ``task_id``'s browser to the idle reaper instead of stopping it now.

    A standalone supervisor attached from ``browser.cdp_url`` has no session record, and it carries the
    tab browser_exec drove plus any dialog queued: stopping it after every turn would lose that state on
    the next one. It is deferred while ``headed`` or while it holds either, and the janitor reaps it on
    idle (``cleanup_inactive_sessions`` → ``cleanup_single_session`` stops the supervisor). A plain
    standalone supervisor with nothing to lose, or a task with a session record, keeps the old immediate
    cleanup (unless headed)."""
    task = task_id or "default"
    bs = _bs()
    with bs._cleanup_lock:
        # The record may sit under an owned key: <task>@<home> (served profile) or <task>::local.
        if any(key == task or bs.owner_task_id(key) == task for key in bs._active_sessions):
            return headed
    supervisor = SUPERVISOR_REGISTRY.get(task)
    if supervisor is None:
        # A saved selection has no socket to reap. Restarting the idle clock on a text-only
        # turn would make the next sweep discard the tab before the browser is used again.
        return headed or SUPERVISOR_REGISTRY.has_idle_tab(task)
    if not (headed or _supervisor_driven_target(task, {}, allow_owner_lookup=False)
            or getattr(supervisor, "has_driven_page", False)
            or supervisor.snapshot().pending_dialogs):
        return False
    update_session_activity(task)
    start_cleanup_thread()
    return True


def cleanup_profile_browsers(home_key: str) -> None:
    """Close one profile home's sessions, CDP supervisors and harness daemons, and drop its cached config
    (``/browser connect`` on a multiplexed gateway). Other profiles' browsers stay."""
    bs = _bs()
    with bs._cleanup_lock:
        keys = [key for key, info in bs._active_sessions.items() if info.get("home_key") == home_key]
    for key in keys:
        cleanup_single_session(key)

    def _stop_supervisors():
        from browser.supervisor import SUPERVISOR_REGISTRY
        SUPERVISOR_REGISTRY.stop_home(home_key)
    _best_effort("CDP supervisor stop", _stop_supervisors)

    def _stop_harness():
        from tools.browser_use_cli import stop_harness_daemons
        stop_harness_daemons(home_key)
    _best_effort("Browser Use harness daemon stop", _stop_harness)
    from browser.session_cloud import reset_caches
    reset_caches(home_key)


def _cleanup_in_owner_scope(cache_key: str) -> None:
    with _session_owner_scope(cache_key):
        cleanup_single_session(cache_key)


def cleanup_all_browsers() -> None:
    """Close every session (gateway shutdown), stop every browser this process launched, reset caches. Each
    session is closed under its owning profile, as the janitor does: a cloud session belongs to that profile's
    provider and credentials."""
    bs = _bs()
    with bs._cleanup_lock:
        keys = list(bs._active_sessions)
    for key in keys:
        _best_effort(f"browser cleanup for {key}", lambda key=key: _cleanup_in_owner_scope(key))

    def _stop_supervisors():
        from browser.supervisor import SUPERVISOR_REGISTRY
        SUPERVISOR_REGISTRY.stop_all()
    _best_effort("CDP supervisor stop", _stop_supervisors)

    def _stop_harness():
        from tools.browser_use_cli import stop_harness_daemons
        stop_harness_daemons()
    _best_effort("Browser Use harness daemon stop", _stop_harness)

    def _stop_launched():
        from browser.launcher import stop_all_browsers
        stop_all_browsers()  # incl. the shared real-profile / persistent-profile browsers
    _best_effort("Chromium stop", _stop_launched)

    def _stop_lightpanda():
        from browser.lightpanda import stop_all_lightpanda
        stop_all_lightpanda()
    _best_effort("Lightpanda stop", _stop_lightpanda)
    from browser.session_cloud import reset_caches
    reset_caches()


def emergency_cleanup_all_sessions() -> None:
    """atexit: close this process's browsers, then reap orphans left by crashed Hermes processes (every
    clean exit sweeps accumulated orphans). Idempotent."""
    bs = _bs()
    if bs._cleanup_done:
        return
    bs._cleanup_done = True
    if bs._active_sessions:
        logger.info("Emergency cleanup: closing %s active session(s)...", len(bs._active_sessions))
    _best_effort("Browser cleanup on exit", cleanup_all_browsers)
    with bs._cleanup_lock:
        bs._active_sessions.clear()
        bs._session_last_activity.clear()
        bs._session_owner_homes.clear()
        bs._cleanup_failures.clear()
        bs._pinned_activity_tasks.clear()
    with _tab_state_lock:
        _shared_tab_activity.clear()
        _session_targets.clear()
        _hermes_created_tabs.clear()
        _browser_prune_locks.clear()
    _best_effort("Orphan reap on exit", reap_orphaned_browser_sessions)


def reap_orphaned_browser_sessions() -> int:
    """Stop Chromium / ``lightpanda serve`` processes whose owning Hermes process is gone (Chromium: in every
    profile this process serves, incl. each live session's owning home)."""
    from browser.launcher import reap_orphaned_browsers
    from browser.lightpanda import reap_orphaned_lightpanda
    bs = _bs()
    with bs._cleanup_lock:
        session_homes = list(bs._session_owner_homes.values())
    reaped = 0
    for name, reap in (("lightpanda", reap_orphaned_lightpanda),
                       ("chromium", lambda: reap_orphaned_browsers(session_homes))):
        try:
            reaped += reap()
        except OSError as exc:
            logger.debug("orphan reap (%s) failed: %s", name, exc)
    if reaped:
        logger.info("Reaped %d orphaned browser process(es) from previous run(s)", reaped)
    return reaped


# ── Inactivity janitor ───────────────────────────────────────────────────────────────────────────────

def _human_holds_shared_browser(cache_key: str) -> bool:
    bs = _bs()
    with bs._cleanup_lock:
        session_info = bs._active_sessions.get(cache_key)
    return bool(session_info) and bs.human_holds_shared_browser(session_info)


def _force_reap(cache_key: str) -> None:
    """Janitor last resort after repeated failures (#100738): drop the record, release the backend."""
    bs = _bs()
    with bs._cleanup_lock:
        session_info = bs._active_sessions.get(cache_key)
    if session_info:
        _remember_supervisor_target(cache_key, session_info)
    _session_cdp.stop_cdp_supervisor(cache_key)
    _forget_session_tracking(cache_key, session=True)  # untracked even if the release below fails
    if session_info:
        release_session_backend(cache_key, session_info)


def _cleanup_one_inactive(cache_key: str, elapsed: int) -> None:
    bs = _bs()
    logger.info("Cleaning up inactive session %s (inactive for %ss)", cache_key, elapsed)
    try:
        with _session_owner_scope(cache_key):
            # Only a task on a configured CDP override (``/browser connect``, ``BROWSER_CDP_URL``,
            # ``browser.cdp_url``: the user's OWN browser) may keep its driven tab across an idle close
            # (``retire_idle_tab``): the next fill/browser_exec reattaches to the same tab instead of the
            # first page of a shared browser. A managed browser (``bu-named-<name>``, ``<task>@<home>``, a
            # ``::local`` sidecar) has no override and its endpoint dies with it: remembering it would leak
            # a dead tab into ``_idle_tabs`` and steal browser_vault's preview default for good.
            if (bs.session_for_task(cache_key)
                    or not _session_cdp.get_cdp_override_raw()
                    or not SUPERVISOR_REGISTRY.retire_idle_tab(cache_key)):
                cleanup_single_session(cache_key)
        _forget_session_tracking(cache_key)
    except Exception as e:  # health: allow BLE001 -- counted; force-reaped after MAX_INACTIVITY_CLEANUP_FAILURES
        with bs._cleanup_lock:
            failures = bs._cleanup_failures[cache_key] = bs._cleanup_failures.get(cache_key, 0) + 1
        if failures < bs.MAX_INACTIVITY_CLEANUP_FAILURES:
            logger.warning("Error cleaning up inactive session %s (attempt %d/%d): %s",
                           cache_key, failures, bs.MAX_INACTIVITY_CLEANUP_FAILURES, e)
            return
        logger.error("Browser cleanup failed %d times for %s; force-reaping: %s", failures, cache_key, e)
        try:
            with _session_owner_scope(cache_key):
                _force_reap(cache_key)
        finally:
            _forget_session_tracking(cache_key, activity=False)


def cleanup_inactive_sessions() -> None:
    """Close sessions idle past ``BROWSER_SESSION_INACTIVITY_TIMEOUT`` (janitor thread), each under its owner
    profile's scope. A human holding the Bot Desktop lease counts as activity."""
    bs = _bs()
    now = time.time()
    with bs._cleanup_lock:
        pinned = bs._pinned_activity_tasks
        # A pinned task also protects the records it owns: the prompt waits on the task, not on one key.
        idle = [(key, int(now - last)) for key, last in bs._session_last_activity.items()
                if key not in pinned and bs.owner_task_id(key) not in pinned
                and now - last > bs.BROWSER_SESSION_INACTIVITY_TIMEOUT]
    for key, elapsed in idle:
        with _session_owner_scope(key):
            if _human_holds_shared_browser(key):
                update_session_activity(key)
                continue
        _cleanup_one_inactive(key, elapsed)
    _best_effort("Shared browser tab sweep", _sweep_shared_browser_tabs)
    _best_effort("Idle harness daemon stop", _stop_idle_named_daemons)
    _best_effort("Idle exec-owned tab cleanup", cleanup_idle_exec_tabs)


def _stop_idle_named_daemons() -> None:
    """Named harness daemons on routes with no session record never reach a teardown (#121095): stop the ones
    idle past their OWNER profile's inactivity timeout, read and applied under that profile's scope (the stop
    reads its env too, never the janitor's launch profile's). A name a live record still maps to is left to
    that record's teardown; use from another process is checked by ``expire_idle_daemon``."""
    bs = _bs()
    with bs._cleanup_lock:
        recorded = frozenset((info.get("home_key") or None, name) for key, info in bs._active_sessions.items()
                             if (name := _named_daemon_name(key)))
    timeouts: dict = {}
    for daemon, home, idle_s in _bu_cli().idle_named_daemon_candidates(keep=recorded):
        # Nothing is untracked before its stop, so a profile that cannot be entered now (its config backend
        # down: a SystemExit subclass) keeps its daemons for the next sweep, and the others still run.
        try:
            with _session_owner_scope(None, home=home or None):
                if home not in timeouts:
                    timeouts[home] = bs._get_session_inactivity_timeout()
                if idle_s > timeouts[home]:
                    _best_effort("Idle harness daemon stop",
                                 lambda d=daemon, t=timeouts[home]: _bu_cli().expire_idle_daemon(d, t))
        except (Exception, ConfigBackendUnavailable) as exc:
            logger.warning("Idle harness daemon check skipped for profile %s: %s", home, exc, exc_info=True)


def _janitor() -> None:
    """Every 30 s: close idle sessions; reap orphans at startup AND every BROWSER_ORPHAN_REAP_INTERVAL."""
    bs = _bs()
    reap_every = max(1, round(bs.BROWSER_ORPHAN_REAP_INTERVAL / 30))
    cycle = 0
    while bs._cleanup_running:
        if cycle % reap_every == 0:
            _best_effort("Orphan reap", reap_orphaned_browser_sessions)
        cycle += 1
        _best_effort("Inactive browser cleanup", cleanup_inactive_sessions)
        bs._cleanup_stop.wait(30)


def start_cleanup_thread() -> None:
    bs = _bs()
    with bs._cleanup_lock:
        if bs._cleanup_thread is None or not bs._cleanup_thread.is_alive():
            bs._cleanup_running = True
            bs._cleanup_stop.clear()
            # health: allow HX012 -- process-wide janitor: each teardown binds its own session owner scope
            bs._cleanup_thread = threading.Thread(target=_janitor, daemon=True, name="browser-cleanup")
            bs._cleanup_thread.start()
            logger.info("Started browser inactivity janitor (timeout: %ss)", bs.BROWSER_SESSION_INACTIVITY_TIMEOUT)


def stop_cleanup_thread() -> None:
    bs = _bs()
    bs._cleanup_running = False
    bs._cleanup_stop.set()
    thread = bs._cleanup_thread
    if thread is not None:
        # A second Ctrl+C during the timed join lands here; the janitor is a daemon thread.
        try:
            thread.join(timeout=5)
        except (SystemExit, KeyboardInterrupt):
            pass
