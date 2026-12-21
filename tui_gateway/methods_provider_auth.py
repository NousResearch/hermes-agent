"""JSON-RPC handlers and live-session hot-swap for OAuth provider auth health.

Exposes ``provider.auth.status`` and ``provider.auth.refresh`` and forwards
``ProviderAuthHealth`` transitions onto the gateway event stream as
``provider.auth.changed``. Bodies are rebound onto server.py's globals
(``method_ctx.bind_module``).
"""

from __future__ import annotations

import logging
import threading
import weakref
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    def _ok(rid: Any, result: dict) -> dict: ...
    def _err(rid: Any, code: int, message: str, data: Any = None) -> dict: ...

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped

_AUTH_HEALTH_ERR = 5410
_listener_lock = threading.Lock()
_listener_unsubscribe: Optional[Callable[[], None]] = None
_authorities_lock = threading.Lock()
_registered_authorities: weakref.WeakSet[Any] = weakref.WeakSet()
logger = logging.getLogger(__name__)


def register_session_authority(authority: Any) -> None:
    """Register a live ``SessionAuthority`` so OAuth recovery can hot-swap its resident agents."""
    if authority is None:
        return
    with _authorities_lock:
        try:
            _registered_authorities.add(authority)
        except TypeError:
            return


_PROVIDER_REFRESHER_SPEC: dict[str, tuple[str, dict[str, Any]]] = {
    "openai-codex": ("_try_refresh_codex_client_credentials", {"force": False}),
    "nous": ("_try_refresh_nous_client_credentials", {"force": False}),
    "anthropic": ("_try_refresh_anthropic_client_credentials", {}),
}


def _session_matches_home(rec: Any, owner_home_key: Optional[str]) -> bool:
    """True when *rec* belongs to *owner_home_key* (missing ``profile_home`` = launch home, never wildcard)."""
    if not owner_home_key:
        return True
    rec_home = rec.get("profile_home") if isinstance(rec, dict) else getattr(rec, "profile_home", None)
    try:
        from hermes_constants import get_process_hermes_home, hermes_home_key

        effective = Path(rec_home) if rec_home else get_process_hermes_home()
        return hermes_home_key(effective) == owner_home_key
    except (OSError, TypeError, ValueError):
        return False


def _hot_swap_live_sessions(provider: str, *, owner_home: Optional[Path] = None) -> int:
    """Refresh cached auth clients on open sessions matching *(provider, owner_home)*."""
    slug = (provider or "").strip().lower()
    spec = _PROVIDER_REFRESHER_SPEC.get(slug)
    if not spec:
        return 0
    method_name, kwargs = spec
    owner_key: Optional[str] = None
    if owner_home is not None:
        from hermes_constants import hermes_home_key

        owner_key = hermes_home_key(owner_home)

    swapped = 0
    with _authorities_lock:
        authorities = list(_registered_authorities)
    if authorities:
        from gateway.session_provider_auth import refresh_authority_provider_credentials

        for authority in authorities:
            try:
                swapped += int(
                    refresh_authority_provider_credentials(
                        authority, slug, method_name, kwargs, owner_home=owner_home
                    )
                    or 0
                )
            except Exception:
                logger.warning("SessionAuthority credential refresh failed for %s", slug, exc_info=True)

    seen_ids: set[int] = set()
    with (globals().get("_sessions_lock") or nullcontext()):
        sessions = list(globals().get("_sessions", {}).values())

    from gateway.session_provider_auth import refresh_single_agent_credentials

    for rec in sessions:
        if not _session_matches_home(rec, owner_key):
            continue
        agent = rec.get("agent") if isinstance(rec, dict) else getattr(rec, "agent", None)
        if agent is None or id(agent) in seen_ids:
            continue
        seen_ids.add(id(agent))
        if refresh_single_agent_credentials(agent, slug, method_name, kwargs):
            swapped += 1
    return swapped


def _deliver_provider_auth_event(health: Any, owner_home: Path) -> None:
    """Route ``provider.auth.changed`` from one snapshot to peers authorized for *owner_home* (fail closed)."""
    payload = health.to_payload()
    try:
        from hermes_constants import get_process_hermes_home, hermes_home_key

        owner_key = hermes_home_key(owner_home)
        launch_key = hermes_home_key(get_process_hermes_home())
        transports_lock = globals().get("_live_transports_lock")
        live_transports = globals().get("_live_transports")
        event_frame = globals().get("_event_frame")
        if transports_lock is not None and live_transports is not None and callable(event_frame):
            with transports_lock:
                peers = list(live_transports)
            if not peers:
                # Stdio-only gateway (no live websocket transports): emit on stdout ONLY if stdio is RPC.
                emit = globals().get("_emit")
                if owner_key == launch_key and globals().get("_stdio_is_rpc_channel") and callable(emit):
                    emit(event_frame("provider.auth.changed", "", payload))
                return
            recipients = [
                peer
                for peer in peers
                if getattr(peer, "host_scoped", False)
                or (
                    (bound := getattr(peer, "skin_home", None))
                    and hermes_home_key(Path(bound)) == owner_key
                )
                or (not getattr(peer, "skin_home", None) and owner_key == launch_key)
            ]
            if not recipients:
                return
            frame = event_frame("provider.auth.changed", "", payload)
            for peer in recipients:
                try:
                    peer.write(frame)
                except Exception:
                    logger.debug("Peer write failed for provider.auth.changed", exc_info=True)
            return
        emit = globals().get("_emit")
        if owner_key == launch_key and globals().get("_stdio_is_rpc_channel") and callable(emit) and callable(event_frame):
            emit(event_frame("provider.auth.changed", "", payload))
    except Exception:
        logger.warning("Scoped provider.auth.changed routing failed; failing closed", exc_info=True)


def _ensure_monitor_started() -> None:
    global _listener_unsubscribe
    with _listener_lock:
        from hermes_cli.provider_auth_monitor import register_health_listener, start_provider_auth_monitor

        if _listener_unsubscribe is not None:
            start_provider_auth_monitor()
            return

        def _on_health(health: Any) -> None:
            from hermes_constants import get_hermes_home

            owner_home = get_hermes_home().resolve()
            if health.status.value == "healthy":
                try:
                    _hot_swap_live_sessions(health.provider, owner_home=owner_home)
                except Exception:
                    logger.warning("Hot-swap hook failed for %s", health.provider, exc_info=True)
            _deliver_provider_auth_event(health, owner_home)

        unsub = register_health_listener(_on_health)
        try:
            start_provider_auth_monitor()
        except Exception:
            unsub()
            raise
        _listener_unsubscribe = unsub


@method("provider.auth.status")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from hermes_cli.provider_auth_monitor import snapshot_provider_auth_health

    try:
        items = snapshot_provider_auth_health()
        _ensure_monitor_started()
        return _ok(rid, {"providers": [item.to_payload() for item in items]})
    except Exception as exc:
        logger.warning("provider.auth.status failed", exc_info=True)
        return _err(rid, _AUTH_HEALTH_ERR, str(exc))


@method("provider.auth.refresh")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from hermes_cli.provider_auth_monitor import report_provider_auth_restored

    _ensure_monitor_started()
    provider = str(params.get("provider") or "").strip().lower()
    if not provider:
        return _err(rid, 4002, "provider is required")
    try:
        health = report_provider_auth_restored(provider, newly_minted=False)
        return _ok(rid, {"health": health.to_payload()})
    except Exception as exc:
        logger.warning("provider.auth.refresh failed for %s", provider, exc_info=True)
        return _err(rid, _AUTH_HEALTH_ERR, str(exc))


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _registry.names()
