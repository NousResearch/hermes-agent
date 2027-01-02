"""JSON-RPC handlers and live-session hot-swap for OAuth provider auth health."""

from __future__ import annotations

import logging
import threading
import weakref
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from .method_ctx import HandlerRegistry, bind_module
from .transport import post_frame

if TYPE_CHECKING:
    def _ok(rid: Any, result: dict) -> dict: ...
    def _err(rid: Any, code: int, message: str, data: Any = None) -> dict: ...

_registry = HandlerRegistry()
method, _profile_scoped = _registry.method, _registry.profile_scoped
_AUTH_HEALTH_ERR = 5410
_listener_lock, _authorities_lock = threading.Lock(), threading.Lock()
_listener_unsubscribe: Optional[Callable[[], None]] = None
_registered_authorities: weakref.WeakSet[Any] = weakref.WeakSet()
logger = logging.getLogger(__name__)

_PROVIDER_REFRESHER_SPEC: dict[str, tuple[str, dict[str, Any]]] = {
    "openai-codex": ("_try_refresh_codex_client_credentials", {"force": False}),
    "nous": ("_try_refresh_nous_client_credentials", {"force": False}),
    "anthropic": ("_try_refresh_anthropic_client_credentials", {}),
}


def register_session_authority(authority: Any) -> None:
    if authority is None:
        return
    with _authorities_lock:
        try:
            _registered_authorities.add(authority)
        except TypeError:
            return


def _owner_is_default_root(owner_key: str) -> bool:
    from hermes_constants import get_default_hermes_root, hermes_home_key

    try:
        return hermes_home_key(get_default_hermes_root()) == owner_key
    except (OSError, RuntimeError, ValueError):
        return False


def _provider_auth_session_home(rec: Any) -> Path:
    from hermes_constants import get_process_hermes_home

    rec_home = rec.get("profile_home") if isinstance(rec, dict) else getattr(rec, "profile_home", None)
    return Path(rec_home) if rec_home else get_process_hermes_home()


def _session_matches_home(rec: Any, owner_home_key: Optional[str], provider: Optional[str] = None) -> bool:
    if not owner_home_key:
        return True
    try:
        from hermes_cli.login_inheritance import profile_inherits_login
        from hermes_constants import hermes_home_key

        home = _provider_auth_session_home(rec)
        if hermes_home_key(home) == owner_home_key:
            return True
        return bool(provider and _owner_is_default_root(owner_home_key)
                    and profile_inherits_login(home, provider))
    except (OSError, TypeError, ValueError):
        return False


def _hot_swap_live_sessions(provider: str, *, owner_home: Optional[Path] = None) -> int:
    slug = (provider or "").strip().lower()
    spec = _PROVIDER_REFRESHER_SPEC.get(slug)
    if not spec:
        return 0
    method_name, kwargs = spec
    from agent.runtime_scope import bind_profile_scope
    from gateway.session_provider_auth import refresh_authority_provider_credentials, refresh_single_agent_credentials
    from hermes_constants import hermes_home_key

    owner_key = hermes_home_key(owner_home) if owner_home is not None else None
    swapped = 0
    with _authorities_lock:
        authorities = list(_registered_authorities)
    for authority in authorities:
        try:
            swapped += int(refresh_authority_provider_credentials(authority, slug, method_name, kwargs, owner_home=owner_home) or 0)
        except Exception:
            logger.warning("SessionAuthority credential refresh failed for %s", slug, exc_info=True)

    seen_ids: set[int] = set()
    with (globals().get("_sessions_lock") or nullcontext()):
        sessions = list(globals().get("_sessions", {}).values())
    for rec in sessions:
        if not _session_matches_home(rec, owner_key, slug):
            continue
        agent = rec.get("agent") if isinstance(rec, dict) else getattr(rec, "agent", None)
        if agent is not None and id(agent) not in seen_ids:
            seen_ids.add(id(agent))
            with bind_profile_scope(_provider_auth_session_home(rec)):
                if refresh_single_agent_credentials(agent, slug, method_name, kwargs):
                    swapped += 1
    return swapped


def _deliver_provider_auth_event(health: Any, owner_home: Path) -> None:
    payload = health.to_payload()
    try:
        from hermes_cli.login_inheritance import profile_inherits_login
        from hermes_constants import get_process_hermes_home, hermes_home_key

        owner_key, launch_key = hermes_home_key(owner_home), hermes_home_key(get_process_hermes_home())
        owner_is_root = _owner_is_default_root(owner_key)
        require_root = str(health.status) != "absent"

        def _peer_covers(p: Any) -> bool:
            if getattr(p, "host_scoped", False):
                return True
            bound = getattr(p, "skin_home", None)
            home = Path(bound) if bound else get_process_hermes_home()
            peer_key = hermes_home_key(home)
            return peer_key == owner_key or (
                owner_is_root and peer_key != owner_key
                and profile_inherits_login(home, health.provider, require_root=require_root)
            )

        lock, live, event_frame = globals().get("_live_transports_lock"), globals().get("_live_transports"), globals().get("_event_frame")
        if lock is not None and live is not None and callable(event_frame):
            with lock:
                peers = list(live)
            if peers:
                recipients = [p for p in peers if _peer_covers(p)]
                if recipients:
                    frame = event_frame("provider.auth.changed", "", payload)
                    for peer in recipients:
                        try:
                            post_frame(peer, frame)
                        except Exception:
                            logger.debug("Peer write failed for provider.auth.changed", exc_info=True)
                return
        stdio_owner = owner_key == launch_key or (
            owner_is_root
            and profile_inherits_login(get_process_hermes_home(), health.provider, require_root=require_root)
        )
        _emit = globals().get("_emit")
        if stdio_owner and globals().get("_stdio_is_rpc_channel") and callable(_emit):
            _emit("provider.auth.changed", "", payload)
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
        return _ok(rid, {"health": report_provider_auth_restored(provider).to_payload()})
    except Exception as exc:
        logger.warning("provider.auth.refresh failed for %s", provider, exc_info=True)
        return _err(rid, _AUTH_HEALTH_ERR, str(exc))


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _registry.names()
