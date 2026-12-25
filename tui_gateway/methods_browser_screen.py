"""Cross-platform CDP Browser Screen JSON-RPC handlers.

Mirrors ``methods_display.py`` for the agent's own browser tabs on every OS (macOS, Linux, Windows):
``browser.tabs`` lists open tabs for the requesting profile; ``browser.observe`` mints a single-use
30 s ticket for ``/api/browser/ws`` plus a server-minted ``viewer_id``; ``browser.control.status`` /
``acquire`` / ``release`` manage the cross-process browser lease; ``browser.input`` and
``browser.action`` send strictly lease-gated CDP input and tab actions.

Bodies are rebound onto server.py's globals (``method_ctx.bind_module``) and reference them bare.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import threading
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    _ok: Any
    _err: Any
    _broadcast_global_event: Any
    _live_transports: Any
    _live_transports_lock: Any
    current_transport: Any

logger = logging.getLogger(__name__)
_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped

_BROWSER_SCREEN_ERR = 5350
_browser_lease_listener_installed = threading.Event()
_browser_lease_listener_lock = threading.Lock()
_cleanup_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="browser-screen-cleanup",
)

_CLEAN_CLOSE = frozenset({1000, 1001})


@dataclass
class _ConnState:
    minted: set[str] = field(default_factory=set)
    leases: set[tuple[str, str]] = field(default_factory=set)
    closed: bool = False
    clean_close: bool = False


# Per-(home_key, target_id) ordering locks so browser.input and browser.action stay strictly ordered
# per tab even while dispatched on the shared _LONG_HANDLERS thread pool.
_target_order_locks_guard = threading.Lock()
_target_order_locks: dict[tuple[str, str], threading.Lock] = {}


def _target_order_lock(home_key: str, target_id: str) -> threading.Lock:
    key = (home_key, target_id)
    with _target_order_locks_guard:
        lock = _target_order_locks.get(key)
        if lock is None:
            if len(_target_order_locks) >= 256:
                _target_order_locks.clear()
            lock = threading.Lock()
            _target_order_locks[key] = lock
        return lock


# Per-transport connection state (minted viewer ids, acquired (home_key, viewer_id) leases, and
# disconnect flag). Unweakrefable transports (e.g. slotted StdioTransport/TeeTransport) fall back
# to id(conn) and are popped on release so no permanent tombstones accumulate.
_browser_conn_states: weakref.WeakKeyDictionary[object, _ConnState] = weakref.WeakKeyDictionary()
_browser_fallback_states: dict[int, _ConnState] = {}
_browser_ids_lock = threading.Lock()

# Cache resolved (home_key, target_id) -> BrowserEndpoint so rapid browser.input / browser.action
# calls skip per-endpoint Target.getTargets queries; evicted on CDP errors or endpoint detachment.
_ENDPOINT_CACHE_MAX = 128
_observed_endpoints: dict[tuple[str, str], Any] = {}
_observed_endpoints_lock = threading.Lock()


def _cache_endpoint(home_key: str, target_id: str, endpoint: Any) -> None:
    key = (home_key, target_id)
    with _observed_endpoints_lock:
        _observed_endpoints.pop(key, None)
        while len(_observed_endpoints) >= _ENDPOINT_CACHE_MAX:
            del _observed_endpoints[next(iter(_observed_endpoints))]
        _observed_endpoints[key] = endpoint


def _cached_endpoint(home_key: str, target_id: str) -> Any:
    with _observed_endpoints_lock:
        return _observed_endpoints.get((home_key, target_id))


def _evict_endpoint(home_key: str, target_id: str) -> None:
    with _observed_endpoints_lock:
        _observed_endpoints.pop((home_key, target_id), None)


def _transport_scoped_profile_key(transport) -> str | None:
    """Return the single profile home key *transport* is pinned to, or None if it has install-wide scope.
    Fails closed (returns ``""``, matching no real profile) when a profile-scoped native grant cannot be resolved."""
    from pathlib import Path

    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import hermes_home_key

    ws = getattr(transport, "ws", None) or getattr(transport, "_ws", None)
    scoped_home = getattr(ws, "_hermes_ticket_profile_home", None) if ws is not None else None
    if scoped_home:
        return hermes_home_key(scoped_home)
    auth = getattr(transport, "auth_identity", None)
    if isinstance(auth, dict) and auth.get("profile_scope") not in (None, "", "host", "all"):
        authority = (getattr(ws, "scope", None) or {}).get("hermes.session_authority") if ws is not None else None
        auth_profile = getattr(authority, "profile_id", None) if authority is not None else None
        if isinstance(auth_profile, (str, Path)) and str(auth_profile).strip():
            return hermes_home_key(auth_profile)
        pid = auth.get("profile_id")
        if isinstance(pid, (str, Path)) and str(pid).strip():
            pid_str = str(pid).strip()
            if Path(pid_str).is_absolute():
                return hermes_home_key(pid_str)
            try:
                return hermes_home_key(get_profile_dir(pid_str))
            except ValueError:
                return ""
        return ""
    return None


def _install_browser_lease_listener() -> None:
    """Once per process: broadcast browser lease transitions only to transports authorized for that profile."""
    if _browser_lease_listener_installed.is_set():
        return
    with _browser_lease_listener_lock:
        if _browser_lease_listener_installed.is_set():
            return
        from browser import screen_lease as _bs_lease

        def _on_change(profile_key: str, lease) -> None:
            def _allowed(transport) -> bool:
                pinned = _transport_scoped_profile_key(transport)
                return pinned is None or pinned == profile_key

            payload = {"profile_key": profile_key, "lease": _bs_lease.public_view(lease)}
            _broadcast_global_event("browser.lease", payload, allow=_allowed)

        _bs_lease.on_change(_on_change)
        _browser_lease_listener_installed.set()


def _conn_state_locked(conn: object) -> _ConnState:
    try:
        state = _browser_conn_states.get(conn)
        if state is None:
            state = _ConnState()
            _browser_conn_states[conn] = state
        return state
    except TypeError:
        return _browser_fallback_states.setdefault(id(conn), _ConnState())


def _browser_minted_for_connection(transport=None) -> set[str]:
    conn = current_transport() if transport is None else transport
    with _browser_ids_lock:
        return _conn_state_locked(conn).minted


def _browser_leases_for_connection(transport=None) -> set[tuple[str, str]]:
    conn = current_transport() if transport is None else transport
    with _browser_ids_lock:
        return _conn_state_locked(conn).leases


def _mint_for_state_locked(state: _ConnState) -> str:
    import secrets  # health: allow PLC0415 -- bind_module rebinds functions onto server.py globals

    viewer_id = secrets.token_urlsafe(16)
    state.minted.add(viewer_id)
    return viewer_id


def _mint_browser_viewer_id(requested: str) -> str:
    """Server-minted viewer identity. ``requested`` is honoured only when THIS connection minted it."""
    import secrets

    mine = _browser_minted_for_connection()
    with _browser_ids_lock:
        if requested and requested in mine:
            return requested
        viewer_id = secrets.token_urlsafe(16)
        mine.add(viewer_id)
        return viewer_id


def _foreign_browser_viewer_id(rid, viewer_id: str):
    mine = _browser_minted_for_connection()
    with _browser_ids_lock:
        owned = viewer_id in mine
    if owned:
        return None
    return _err(
        rid,
        _BROWSER_SCREEN_ERR,
        "viewer_id was not minted for this connection; call browser.observe or browser.control.acquire first",
        data={"code": "viewer_mismatch"},
    )


def _is_holder_for_connection(viewer_id: str, lease) -> bool:
    from browser import screen_lease as _bs_lease

    if not viewer_id or lease.holder != _bs_lease.HUMAN or lease.viewer_id != viewer_id:
        return False
    mine = _browser_minted_for_connection()
    with _browser_ids_lock:
        return viewer_id in mine


def _release_pairs_worker(pairs: list[tuple[str, str]]) -> None:
    from browser import screen_lease as _bs_lease

    for home_key, vid in pairs:
        try:
            _bs_lease.release(vid, profile_key=home_key)
        except Exception as exc:  # health: allow BLE001 -- disconnect cleanup must finish every profile
            logger.warning("browser screen lease release on disconnect failed: %s", _safe_err_text(exc))


def release_browser_screen_for_transport(transport, *, close_code: int | None = None) -> None:
    """Tear down browser-screen state for *transport* on disconnect.

    Clean closes (WebSocket 1000/1001, or non-WS local transports with no close code) release any
    held browser leases off-loop. Unexpected WebSocket drops (e.g. 1006 network/proxy drops or
    send/receive errors where close_code is None on a WS transport) KEEP the human lease intact
    so the agent never resumes mid-login — the 300 s idle timeout or a reconnecting client calling
    ``browser.control.acquire`` handles recovery."""
    if transport is None:
        return
    has_ws = getattr(transport, "ws", None) is not None or getattr(transport, "_ws", None) is not None
    clean = (close_code in _CLEAN_CLOSE) if close_code is not None else (not has_ws)
    with _browser_ids_lock:
        try:
            state = _browser_conn_states.pop(transport, None)
        except TypeError:
            state = _browser_fallback_states.pop(id(transport), None)
        if state is None:
            return
        state.closed = True
        state.clean_close = clean
        pairs = list(state.leases) if clean else []
        state.leases.clear()
        state.minted.clear()
    if not pairs:
        return
    # Epoch-end listeners clear any viewport overrides off-loop as well; run release in a worker
    # so file locking / CDP cleanup never stalls unrelated gateway connections.
    _cleanup_pool.submit(_release_pairs_worker, pairs)


def _safe_err_text(exc: object) -> str:
    from agent.redaction.cdp_path import redact_cdp_url

    return redact_cdp_url(exc)


def _redact_tabs_for_non_holder(tabs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip sensitive page URLs and titles while another human holds control of this profile."""
    return [{**tab, "url": "", "title": ""} for tab in tabs]


def _bot_desktop_human_holds(profile_key: Optional[str] = None) -> bool:
    """True when the Linux Bot Desktop lease is held by a human for *profile_key*."""
    with contextlib.suppress(Exception):  # health: allow BLE001 -- optional Linux Bot Desktop module
        from bots.desktop import lease as _bd_lease
        return bool(_bd_lease.human_holds(profile_key=profile_key))
    return False


def _endpoint_shares_bot_desktop(backend: Optional[str]) -> bool:
    """Cloud and remote CDP override browsers do not run on the local Bot Desktop Xvnc display."""
    return backend not in ("cloud", "cdp_override")


def _can_see_tab_metadata(viewer_id: str, lease_before, lease_after) -> bool:
    """True only when neither the pre-read nor post-read lease denies visibility and no foreign
    human takeover (including an A -> B -> A jump) could have occurred between the two reads."""
    from browser import screen_lease as _bs_lease

    for lease in (lease_before, lease_after):
        if lease.holder == _bs_lease.HUMAN and not _is_holder_for_connection(viewer_id, lease):
            return False
    if lease_after.epoch == lease_before.epoch:
        return True
    if lease_after.epoch == lease_before.epoch + 1:
        if lease_before.holder != _bs_lease.HUMAN and lease_after.holder == _bs_lease.HUMAN:
            return _is_holder_for_connection(viewer_id, lease_after)
        if lease_before.holder == _bs_lease.HUMAN and lease_after.holder != _bs_lease.HUMAN:
            return bool(viewer_id) and lease_after.last_holder_viewer_id == viewer_id
    return False


@method("browser.tabs")
@_profile_scoped
def _(rid, params: dict) -> dict:
    _install_browser_lease_listener()
    from browser import screen as _bs_screen, screen_lease as _bs_lease
    from hermes_constants import hermes_home_key

    try:
        session_id = str(params.get("session_id") or "").strip() or None
        only_owned = bool(params.get("only_owned"))
        viewer_id = str(params.get("viewer_id") or "").strip()
        lease_before = _bs_lease.get()
        bd_before = _bot_desktop_human_holds()
        running, tabs = _bs_screen.list_profile_tabs(session_id=session_id, only_owned=only_owned)
        lease = _bs_lease.get()
        bd_after = _bot_desktop_human_holds()
        if not _can_see_tab_metadata(viewer_id, lease_before, lease):
            tabs = _redact_tabs_for_non_holder(tabs)
        elif bd_before or bd_after:
            tabs = [
                ({**t, "url": "", "title": ""} if _endpoint_shares_bot_desktop(t.get("backend")) else t)
                for t in tabs
            ]
        home_key = hermes_home_key()
        return _ok(
            rid,
            {
                "profile_key": home_key,
                "running": running,
                "lease": _bs_lease.public_view(lease),
                "tabs": tabs,
            },
        )
    except Exception as exc:  # health: allow BLE001 -- RPC boundary returns structured error
        logger.debug("browser.tabs failed: %s", _safe_err_text(exc))
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))


@method("browser.observe")
@_profile_scoped
def _(rid, params: dict) -> dict:
    _install_browser_lease_listener()
    from browser import screen as _bs_screen, screen_lease as _bs_lease
    from hermes_cli import webapp_sign_in
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from hermes_cli.web_session_sockets import BROWSER_SCREEN_SOCKET, original_admission_of
    from hermes_constants import get_hermes_home, hermes_home_key

    target_id = str(params.get("target_id") or "").strip()
    if not target_id:
        return _err(rid, _BROWSER_SCREEN_ERR, "target_id required", data={"code": "tab_not_found"})
    try:
        transport = current_transport()
        ws = getattr(transport, "ws", None) or getattr(transport, "_ws", None)
        admitted = original_admission_of(ws)
        if admitted is not None and not webapp_sign_in.is_current(admitted):
            return _err(rid, _BROWSER_SCREEN_ERR, "session credential was rotated; sign in again", data={"code": "signed_out"})
        lease_before = _bs_lease.get()
        resolved = _bs_screen.resolve_target(target_id)
        if resolved is None:
            return _err(rid, _BROWSER_SCREEN_ERR, f"tab not found: {target_id}", data={"code": "tab_not_found"})
        if admitted is not None and not webapp_sign_in.is_current(admitted):
            return _err(rid, _BROWSER_SCREEN_ERR, "session credential was rotated; sign in again", data={"code": "signed_out"})
        endpoint, tab_info = resolved
        max_w, max_h, quality = _bs_screen.clamp_screencast_options(
            params.get("max_width"),
            params.get("max_height"),
            params.get("quality"),
        )
        viewer_id = _mint_browser_viewer_id(str(params.get("viewer_id") or "").strip())
        home_key = hermes_home_key()
        extra = {
            "socket": BROWSER_SCREEN_SOCKET,
            "hermes_home": str(get_hermes_home()),
            "viewer_id": viewer_id,
            "target_id": target_id,
            "cdp_url": endpoint.cdp_url,
            "backend": endpoint.backend,
            "max_width": max_w,
            "max_height": max_h,
            "quality": quality,
        }
        if admitted is not None:
            extra["admitted_with"] = admitted
        ticket = mint_ticket(user_id=f"browser:{viewer_id}", provider="browser-screen", extra=extra)
        _cache_endpoint(home_key, target_id, endpoint)
        _bs_screen.note_observer_interest(home_key, ttl_s=30.0, cdp_url=endpoint.cdp_url)
        _bs_screen.touch_profile_browser_activity(home_key, cdp_url=endpoint.cdp_url)
        lease = _bs_lease.get()
        if not _can_see_tab_metadata(viewer_id, lease_before, lease) or (
            _endpoint_shares_bot_desktop(endpoint.backend) and _bot_desktop_human_holds(home_key)
        ):
            tab_info = {**tab_info, "url": "", "title": ""}
        return _ok(
            rid,
            {
                "ticket": ticket,
                "path": "/api/browser/ws",
                "viewer_id": viewer_id,
                "profile_key": home_key,
                "tab": tab_info,
                "lease": _bs_lease.public_view(lease),
            },
        )
    except Exception as exc:  # health: allow BLE001 -- RPC boundary returns structured error
        logger.debug("browser.observe failed: %s", _safe_err_text(exc))
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))


@method("browser.control.status")
@_profile_scoped
def _(rid, params: dict) -> dict:
    _install_browser_lease_listener()
    from browser import screen_lease as _bs_lease
    from hermes_constants import hermes_home_key

    viewer_id = str(params.get("viewer_id") or "").strip()
    lease = _bs_lease.get()
    return _ok(
        rid,
        {
            "profile_key": hermes_home_key(),
            "lease": _bs_lease.public_view(lease),
            "by_you": _is_holder_for_connection(viewer_id, lease) and not _bot_desktop_human_holds(),
        },
    )


@method("browser.control.acquire")
@_profile_scoped
def _(rid, params: dict) -> dict:
    _install_browser_lease_listener()
    from browser import screen as _bs_screen, screen_lease as _bs_lease
    from hermes_constants import hermes_home_key

    conn = current_transport()
    with _browser_ids_lock:
        state = _conn_state_locked(conn)
    requested = str(params.get("viewer_id") or "").strip()
    if requested:
        with _browser_ids_lock:
            owned = requested in state.minted
        if not owned:
            return _err(
                rid,
                _BROWSER_SCREEN_ERR,
                "viewer_id was not minted for this connection; call browser.observe or browser.control.acquire first",
                data={"code": "viewer_mismatch"},
            )
        viewer_id = requested
    else:
        with _browser_ids_lock:
            if state.closed:
                return _err(rid, _BROWSER_SCREEN_ERR, "connection closed during control acquire", data={"code": "not_holder"})
            viewer_id = _mint_for_state_locked(state)
    home_key = hermes_home_key()
    target_id = str(params.get("target_id") or "").strip() or None
    reason = str(params.get("reason") or "")
    cached_ep = _cached_endpoint(home_key, target_id) if target_id else None
    shares_desktop = _endpoint_shares_bot_desktop(getattr(cached_ep, "backend", None))
    if shares_desktop and _bot_desktop_human_holds(home_key):
        return _err(rid, _BROWSER_SCREEN_ERR, "a human holds the Bot Desktop screen", data={"code": "human_has_control"})
    with _browser_ids_lock:
        if state.closed:
            return _err(rid, _BROWSER_SCREEN_ERR, "connection closed during control acquire", data={"code": "not_holder"})
    _bs_screen.touch_profile_browser_activity(home_key)
    lease = _bs_lease.acquire(viewer_id, target_id=target_id, reason=reason)
    # Re-check after acquire to prevent a dual-holder race across the two separate lease files.
    if shares_desktop and _bot_desktop_human_holds(home_key):
        _bs_lease.release(viewer_id, profile_key=home_key, epoch=lease.epoch)
        return _err(rid, _BROWSER_SCREEN_ERR, "a human holds the Bot Desktop screen", data={"code": "human_has_control"})
    already_closed = False
    clean_close = False
    with _browser_ids_lock:
        if state.closed:
            already_closed = True
            clean_close = state.clean_close
        else:
            state.leases.add((home_key, viewer_id))
    if already_closed:
        if clean_close:
            _bs_lease.release(viewer_id, profile_key=home_key, epoch=lease.epoch)
        return _err(rid, _BROWSER_SCREEN_ERR, "connection closed during control acquire", data={"code": "not_holder"})
    return _ok(
        rid,
        {
            "profile_key": home_key,
            "viewer_id": viewer_id,
            "lease": _bs_lease.public_view(lease),
            "by_you": True,
        },
    )


@method("browser.control.release")
@_profile_scoped
def _(rid, params: dict) -> dict:
    _install_browser_lease_listener()
    from browser import screen_lease as _bs_lease
    from hermes_constants import hermes_home_key

    viewer_id = str(params.get("viewer_id") or "").strip() or None
    force = bool(params.get("force"))
    if viewer_id is not None and not force and (refused := _foreign_browser_viewer_id(rid, viewer_id)) is not None:
        return refused
    home_key = hermes_home_key()
    lease = _bs_lease.release(viewer_id, unless_human=viewer_id is None and not force)
    if viewer_id is None and lease.holder == _bs_lease.HUMAN:
        return _err(
            rid,
            _BROWSER_SCREEN_ERR,
            "viewer_id required to release another viewer's lease (or pass force: true)",
            data={"code": "viewer_mismatch"},
        )
    if viewer_id is not None and lease.holder != _bs_lease.HUMAN:
        leases = _browser_leases_for_connection()
        with _browser_ids_lock:
            leases.discard((home_key, viewer_id))
    return _ok(
        rid,
        {
            "profile_key": home_key,
            "lease": _bs_lease.public_view(lease),
            "by_you": False,
        },
    )


def _not_holder_err(rid):
    return _err(
        rid,
        _BROWSER_SCREEN_ERR,
        "you do not hold control of this browser; call browser.control.acquire first",
        data={"code": "not_holder"},
    )


def _require_holder(rid, params: dict, *, touch_activity: bool = True):
    """Validate connection-minted ``viewer_id``, active human lease epoch, and target resolution."""
    from browser import screen as _bs_screen, screen_lease as _bs_lease
    from hermes_constants import hermes_home_key

    viewer_id = str(params.get("viewer_id") or "").strip()
    if not viewer_id:
        return None, _err(rid, _BROWSER_SCREEN_ERR, "viewer_id required", data={"code": "viewer_mismatch"})
    if (refused := _foreign_browser_viewer_id(rid, viewer_id)) is not None:
        return None, refused
    home_key = hermes_home_key()
    admitted_epoch = _bs_lease.holder_epoch(viewer_id, profile_key=home_key)
    if admitted_epoch is None:
        return None, _not_holder_err(rid)
    target_id = str(params.get("target_id") or "").strip()
    if not target_id:
        return None, _err(rid, _BROWSER_SCREEN_ERR, f"tab not found: {target_id}", data={"code": "tab_not_found"})
    endpoint = _cached_endpoint(home_key, target_id)
    if endpoint is not None:
        live_urls = {ep.cdp_url for ep in _bs_screen.discover_profile_endpoints(home_key)}
        if endpoint.cdp_url not in live_urls:
            _evict_endpoint(home_key, target_id)
            endpoint = None
    if endpoint is None:
        resolved = _bs_screen.resolve_target(target_id)
        if resolved is None:
            return None, _err(rid, _BROWSER_SCREEN_ERR, f"tab not found: {target_id}", data={"code": "tab_not_found"})
        endpoint, _ = resolved
        _cache_endpoint(home_key, target_id, endpoint)
    # Revalidate ownership after target resolution and refresh activity when requested.
    if touch_activity:
        checked = _bs_lease.touch(viewer_id, profile_key=home_key, epoch=admitted_epoch)
    else:
        checked = _bs_lease.get(profile_key=home_key)
    if checked.holder != _bs_lease.HUMAN or checked.viewer_id != viewer_id or checked.epoch != admitted_epoch:
        return None, _not_holder_err(rid)
    if _endpoint_shares_bot_desktop(getattr(endpoint, "backend", None)) and _bot_desktop_human_holds(home_key):
        return None, _err(rid, _BROWSER_SCREEN_ERR, "a human holds the Bot Desktop screen", data={"code": "human_has_control"})
    return (home_key, viewer_id, admitted_epoch, target_id, endpoint), None


@method("browser.input")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from browser import screen as _bs_screen, screen_input as _bs_input, screen_lease as _bs_lease

    home_key = ""
    target_id = ""
    try:
        ctx, err = _require_holder(rid, params, touch_activity=True)
        if err is not None:
            return err
        assert ctx is not None
        home_key, viewer_id, admitted_epoch, target_id, endpoint = ctx
        events = params.get("events")
        if not isinstance(events, list):
            return _err(rid, _BROWSER_SCREEN_ERR, "events must be a list")

        def _still_holder() -> bool:
            if _endpoint_shares_bot_desktop(getattr(endpoint, "backend", None)) and _bot_desktop_human_holds(home_key):
                return False
            return _bs_lease.viewer_may_send_input(viewer_id, profile_key=home_key, epoch=admitted_epoch)

        with _target_order_lock(home_key, target_id):
            _bs_screen.touch_profile_browser_activity(home_key, cdp_url=endpoint.cdp_url)
            answer = _bs_input.dispatch_input(
                endpoint.cdp_url,
                target_id,
                events,
                check_focus=bool(params.get("check_focus")),
                check_still_holder=_still_holder,
            )
        return _ok(rid, answer)
    except _bs_input.ControlLostError:
        return _not_holder_err(rid)
    except ValueError as exc:
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))
    except Exception as exc:  # health: allow BLE001 -- CDP transport failure reported as RPC error
        if home_key and target_id:
            _evict_endpoint(home_key, target_id)
        logger.debug("browser.input failed: %s", _safe_err_text(exc))
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))


@method("browser.action")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from browser import screen as _bs_screen, screen_input as _bs_input, screen_lease as _bs_lease

    home_key = ""
    target_id = ""
    try:
        action = str(params.get("action") or "").strip()
        touch_activity = action != "focused_field"
        ctx, err = _require_holder(rid, params, touch_activity=touch_activity)
        if err is not None:
            return err
        assert ctx is not None
        home_key, viewer_id, admitted_epoch, target_id, endpoint = ctx

        def _still_holder() -> bool:
            if _endpoint_shares_bot_desktop(getattr(endpoint, "backend", None)) and _bot_desktop_human_holds(home_key):
                return False
            return _bs_lease.viewer_may_send_input(viewer_id, profile_key=home_key, epoch=admitted_epoch)

        with _target_order_lock(home_key, target_id):
            if touch_activity:
                _bs_screen.touch_profile_browser_activity(home_key, cdp_url=endpoint.cdp_url)
            answer = _bs_input.run_action(
                endpoint.cdp_url,
                target_id,
                action,
                params,
                home_key=home_key,
                viewer_id=viewer_id,
                lease_epoch=admitted_epoch,
                resizable=endpoint.resizable,
                check_still_holder=_still_holder,
            )
        return _ok(rid, answer)
    except _bs_input.ControlLostError:
        return _not_holder_err(rid)
    except ValueError as exc:
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))
    except Exception as exc:  # health: allow BLE001 -- CDP transport failure reported as RPC error
        if home_key and target_id:
            _evict_endpoint(home_key, target_id)
        logger.debug("browser.action failed: %s", _safe_err_text(exc))
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | frozenset({
        "browser.tabs",
        "browser.observe",
        "browser.input",
        "browser.action",
    })
