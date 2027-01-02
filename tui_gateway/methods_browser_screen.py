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
import contextvars
import logging
import threading
from typing import TYPE_CHECKING, Any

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
_browser_ids_lock = threading.Lock()
# Profile, endpoint, full target and positively attributed session at observation time.
_ViewerTarget = tuple[str, str, str, str | None]


class _BrowserConnection:
    """One FIFO for a client's gestures, actions and handback. No other client waits on it."""

    def __init__(self):
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser-rpc")
        self.viewers: dict[str, _ViewerTarget] = {}
        self.closed = False


_browser_connections: dict[object, _BrowserConnection] = {}
_browser_connection: contextvars.ContextVar[_BrowserConnection] = contextvars.ContextVar("browser_connection")


def browser_worker(transport):
    with _browser_ids_lock:
        if transport not in _browser_connections:
            _browser_connections[transport] = _BrowserConnection()
        connection = _browser_connections[transport]
        _browser_connection.set(connection)
        return connection.worker


def forget_browser_connection(transport) -> None:
    # A dropped control socket may mean the person is still entering credentials.
    # Retire its capabilities. Only explicit handback or idle expiry opens the fence.
    with _browser_ids_lock:
        connection = _browser_connections.pop(transport, None)
    if connection is not None:
        # A release already received must still run behind any earlier input.
        connection.closed = True
        connection.worker.shutdown(wait=False)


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
    if isinstance(auth, dict) and auth.get("profile_scope") == "profile":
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
    from browser.screen import lease as _bs_lease

    def _on_change(profile_key: str, lease) -> None:
        def _allowed(transport) -> bool:
            pinned = _transport_scoped_profile_key(transport)
            return pinned is None or pinned == profile_key

        payload = {"profile_key": profile_key, "lease": _bs_lease.public_view(lease)}
        _broadcast_global_event("browser.lease", payload, allow=_allowed)

    with _browser_ids_lock:
        if not _browser_lease_listener_installed.is_set():
            _bs_lease.on_change(_on_change)
            _browser_lease_listener_installed.set()


def _browser_viewer(viewer_id: str) -> _ViewerTarget | None:
    connection = _browser_connection.get()
    return None if connection.closed else connection.viewers.get(viewer_id)


def _mint_browser_viewer_id(requested: str, target: _ViewerTarget) -> str:
    """Reuse a viewer only on the connection and exact target that minted it."""
    import secrets

    connection = _browser_connection.get()
    if connection.closed:
        raise ConnectionError("Browser viewer disconnected.")
    if requested and connection.viewers.get(requested) == target:
        return requested
    viewer_id = secrets.token_urlsafe(16)
    connection.viewers[viewer_id] = target
    return viewer_id


def _foreign_browser_viewer_id(rid, viewer_id: str):
    if _browser_viewer(viewer_id) is not None:
        return None
    return _err(
        rid,
        _BROWSER_SCREEN_ERR,
        "viewer_id was not minted for this connection; call browser.observe or browser.control.acquire first",
        data={"code": "viewer_mismatch"},
    )


def _is_holder_for_connection(viewer_id: str, lease) -> bool:
    from browser.screen import lease as _bs_lease

    if not viewer_id or lease.holder != _bs_lease.HUMAN or lease.viewer_id != viewer_id:
        return False
    return _browser_viewer(viewer_id) is not None


def _desktop_epoch() -> int | None:
    from bots.desktop import lease as desktop

    lease = desktop.get()
    return None if lease.holder == desktop.HUMAN else lease.epoch


def _local_tab(backend: str) -> bool:
    return backend in ("local", "real_profile")


def _desktop_busy(rid):
    return _err(rid, _BROWSER_SCREEN_ERR, "Bot Desktop is under human control.", data={"code": "browser_busy"})


def _safe_err_text(exc: object) -> str:
    from agent.redaction.cdp_path import redact_cdp_url

    return redact_cdp_url(exc)


def _redact_tabs_for_non_holder(tabs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip sensitive page URLs and titles while another human holds control of this profile."""
    return [{**tab, "url": "", "title": ""} for tab in tabs]


def _can_see_tab_metadata(viewer_id: str, lease_before, lease_after) -> bool:
    """True only when neither the pre-read nor post-read lease denies visibility and no foreign
    human takeover (including an A -> B -> A jump) could have occurred between the two reads."""
    from browser.screen import lease as _bs_lease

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
    from browser.screen import activity, targets as _bs_screen, lease as _bs_lease
    from hermes_constants import hermes_home_key

    try:
        session_id = str(params.get("session_id") or "").strip() or None
        only_owned = bool(params.get("only_owned"))
        viewer_id = str(params.get("viewer_id") or "").strip()
        desktop_before = _desktop_epoch()
        lease_before = _bs_lease.get()
        running, tabs = _bs_screen.list_profile_tabs(session_id=session_id, only_owned=only_owned)
        lease = _bs_lease.get()
        if not _can_see_tab_metadata(viewer_id, lease_before, lease):
            tabs = _redact_tabs_for_non_holder(tabs)
        elif desktop_before is None or desktop_before != _desktop_epoch():
            tabs = [{**tab, "url": "", "title": ""} if _local_tab(tab["backend"]) else tab for tab in tabs]
        home_key = hermes_home_key()
        if session_id and any(tab["owned"] for tab in tabs):
            activity.note_observer_interest(home_key, session_id=session_id, ttl_s=15.0)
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
    from browser.screen import activity, targets as _bs_screen, lease as _bs_lease
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from hermes_cli.webapp_sign_in import is_current
    from hermes_cli.web_session_sockets import BROWSER_SCREEN_SOCKET, original_admission_of
    from hermes_constants import get_hermes_home, hermes_home_key

    target_id = str(params.get("target_id") or "").strip()
    if not target_id:
        return _err(rid, _BROWSER_SCREEN_ERR, "target_id required", data={"code": "tab_not_found"})
    try:
        transport = current_transport()
        ws = getattr(transport, "ws", None) or getattr(transport, "_ws", None)
        admitted = original_admission_of(ws)
        if admitted is not None and not is_current(admitted):
            return _err(rid, _BROWSER_SCREEN_ERR, "session credential was rotated; sign in again", data={"code": "signed_out"})
        desktop_before = _desktop_epoch()
        lease_before = _bs_lease.get()
        resolved = _bs_screen.resolve_target(target_id)
        if resolved is None:
            return _err(rid, _BROWSER_SCREEN_ERR, f"tab not found: {target_id}", data={"code": "tab_not_found"})
        if admitted is not None and not is_current(admitted):
            return _err(rid, _BROWSER_SCREEN_ERR, "session credential was rotated; sign in again", data={"code": "signed_out"})
        endpoint, tab_info = resolved
        shared = _local_tab(endpoint.backend)
        if shared and (desktop_before is None or desktop_before != _desktop_epoch()):
            return _desktop_busy(rid)
        session_id = str(params.get("session_id") or "").strip()
        if session_id and tab_info.get("session_id") != session_id:
            return _err(rid, _BROWSER_SCREEN_ERR, "Tab unavailable in this session.", data={"code": "tab_not_found"})
        from browser.screen.stream import clamp_screencast_options
        max_w, max_h, quality = clamp_screencast_options(
            params.get("max_width"),
            params.get("max_height"),
            params.get("quality"),
        )
        home_key = hermes_home_key()
        target = (home_key, endpoint.cdp_url, target_id, tab_info.get("session_id"))
        viewer_id = _mint_browser_viewer_id(str(params.get("viewer_id") or "").strip(), target)
        extra = {
            "socket": BROWSER_SCREEN_SOCKET,
            "desktop_epoch": desktop_before if shared else None,
            "hermes_home": str(get_hermes_home()),
            "viewer_id": viewer_id,
            "target_id": target_id,
            "cdp_url": endpoint.cdp_url,
            "max_width": max_w,
            "max_height": max_h,
            "quality": quality,
        }
        if admitted is not None:
            extra["admitted_with"] = admitted
        ticket = mint_ticket(user_id=f"browser:{viewer_id}", provider="browser-screen", extra=extra)
        activity.note_observer_interest(home_key, cdp_url=endpoint.cdp_url)
        lease = _bs_lease.get()
        if not _can_see_tab_metadata(viewer_id, lease_before, lease):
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
    from browser.screen import lease as _bs_lease
    from hermes_constants import hermes_home_key

    viewer_id = str(params.get("viewer_id") or "").strip()
    lease = _bs_lease.get()
    return _ok(
        rid,
        {
            "profile_key": hermes_home_key(),
            "lease": _bs_lease.public_view(lease),
            "by_you": _is_holder_for_connection(viewer_id, lease),
        },
    )


@method("browser.control.acquire")
@_profile_scoped
def _(rid, params: dict) -> dict:
    _install_browser_lease_listener()
    from browser.screen import activity, targets as _bs_screen, lease as _bs_lease
    from hermes_constants import hermes_home_key

    home_key = hermes_home_key()
    requested = str(params.get("viewer_id") or "").strip()
    if requested and (refused := _foreign_browser_viewer_id(rid, requested)) is not None:
        return refused
    target_id = str(params.get("target_id") or "").strip()
    resolved = _bs_screen.resolve_target(target_id)
    if not resolved:
        return _err(rid, _BROWSER_SCREEN_ERR, "Tab closed.", data={"code": "tab_not_found"})
    endpoint, tab = resolved
    if params.get("session_id") and params["session_id"] != tab.get("session_id"):
        return _err(rid, _BROWSER_SCREEN_ERR, "Tab unavailable in this session.", data={"code": "tab_not_found"})
    target = (home_key, endpoint.cdp_url, target_id, tab.get("session_id"))
    if requested and _browser_viewer(requested) != target:
        return _err(rid, _BROWSER_SCREEN_ERR, "The observed tab changed.", data={"code": "viewer_mismatch"})
    viewer_id = requested or _mint_browser_viewer_id("", target)
    try:
        lease = _bs_lease.acquire(
            viewer_id, target_id=target_id, reason=str(params.get("reason") or ""),
            endpoint_id=activity.endpoint_id(endpoint.cdp_url), shared_display=_local_tab(endpoint.backend),
        )
    except _bs_lease.BrowserBusy as exc:
        return _err(rid, _BROWSER_SCREEN_ERR, str(exc), data={"code": "browser_busy"})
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
    from browser.screen import lease as _bs_lease
    from hermes_constants import hermes_home_key

    viewer_id = str(params.get("viewer_id") or "").strip()
    home_key = hermes_home_key()
    held = _bs_lease.get()
    # A closed target still needs handback. Never resolve a replacement by URL or tab order.
    if (viewer_id not in _browser_connection.get().viewers or held.viewer_id != viewer_id
            or held.target_id != params.get("target_id") or held.epoch != params.get("epoch")):
        return _not_holder_err(rid)
    lease = _bs_lease.release(viewer_id, epoch=held.epoch)
    if lease.holder == _bs_lease.HUMAN:
        return _not_holder_err(rid)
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
    from browser.screen import targets as _bs_screen, lease as _bs_lease
    from hermes_constants import hermes_home_key

    viewer_id = str(params.get("viewer_id") or "").strip()
    if not viewer_id:
        return None, _err(rid, _BROWSER_SCREEN_ERR, "viewer_id required", data={"code": "viewer_mismatch"})
    if (refused := _foreign_browser_viewer_id(rid, viewer_id)) is not None:
        return None, refused
    home_key = hermes_home_key()
    admitted_epoch = _bs_lease.holder_epoch(viewer_id, profile_key=home_key)
    if admitted_epoch is None or params.get("epoch") != admitted_epoch:
        return None, _not_holder_err(rid)
    target_id = str(params.get("target_id") or "").strip()
    observed = _browser_viewer(viewer_id)
    if not observed or observed[0] != home_key or observed[2] != target_id:
        return None, _not_holder_err(rid)
    endpoint = _bs_screen.lookup_endpoint(observed[1], target_id, observed[3])
    if endpoint is None:
        return None, _err(rid, _BROWSER_SCREEN_ERR, f"tab not found: {target_id}", data={"code": "tab_not_found"})
    # Revalidate after discovery, including a disconnect while it was running.
    if _browser_viewer(viewer_id) != observed:
        return None, _not_holder_err(rid)
    if touch_activity:
        checked = _bs_lease.touch(viewer_id, profile_key=home_key, epoch=admitted_epoch)
    else:
        checked = _bs_lease.get(profile_key=home_key)
    if checked.holder != _bs_lease.HUMAN or checked.viewer_id != viewer_id or checked.epoch != admitted_epoch or checked.target_id != target_id:
        return None, _not_holder_err(rid)
    return (home_key, viewer_id, admitted_epoch, target_id, endpoint), None


@method("browser.input")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from browser.screen import input as _bs_input, lease as _bs_lease

    try:
        events = params.get("events") or []
        active = any(e.get("kind") != "mouse" or e.get("action") != "hover" for e in events)
        ctx, err = _require_holder(rid, params, touch_activity=active)
        if err is not None:
            return err
        assert ctx is not None
        home_key, viewer_id, admitted_epoch, target_id, endpoint = ctx

        def _still_holder() -> bool:
            return _browser_viewer(viewer_id) is not None and _bs_lease.viewer_may_send_input(
                viewer_id, profile_key=home_key, epoch=admitted_epoch,
            )

        answer = _bs_input.dispatch_input(
            endpoint.cdp_url,
            target_id,
            events,
            check_focus=bool(params.get("check_focus")),
            owner=(home_key, admitted_epoch),
            check_still_holder=_still_holder,
        )
        return _ok(rid, answer)
    except _bs_input.ControlLostError:
        return _not_holder_err(rid)
    except ValueError as exc:
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))
    except Exception as exc:  # health: allow BLE001 -- CDP transport failure reported as RPC error
        logger.debug("browser.input failed: %s", _safe_err_text(exc))
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))


@method("browser.action")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from browser.screen import input as _bs_input, lease as _bs_lease

    try:
        action = str(params.get("action") or "").strip()
        touch_activity = action != "focused_field"
        ctx, err = _require_holder(rid, params, touch_activity=touch_activity)
        if err is not None:
            return err
        assert ctx is not None
        home_key, viewer_id, admitted_epoch, target_id, endpoint = ctx

        def _still_holder() -> bool:
            return _browser_viewer(viewer_id) is not None and _bs_lease.viewer_may_send_input(
                viewer_id, profile_key=home_key, epoch=admitted_epoch,
            )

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
        logger.debug("browser.action failed: %s", _safe_err_text(exc))
        return _err(rid, _BROWSER_SCREEN_ERR, _safe_err_text(exc))


BROWSER_SCREEN_METHODS = frozenset(_registry.names())


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
