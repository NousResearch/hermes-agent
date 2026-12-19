"""JSON-RPC handlers and live-session hot-swap for OAuth provider auth health.

Exposes ``provider.auth.status`` and ``provider.auth.refresh`` and forwards
``ProviderAuthHealth`` transitions onto the gateway event stream as
``provider.auth.changed``. Bodies are rebound onto server.py's globals
(``method_ctx.bind_module``).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    def _ok(rid: Any, result: dict) -> dict: ...
    def _err(rid: Any, code: int, message: str, data: Any = None) -> dict: ...
    def _broadcast_global_event(event: str, payload: dict | None = None, *, skip: Any = frozenset()) -> None: ...

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped

_AUTH_HEALTH_ERR = 5410
_listener_lock = threading.Lock()
_listener_unsubscribe: Optional[Callable[[], None]] = None
logger = logging.getLogger(__name__)

_PROVIDER_REFRESHER_SPEC: dict[str, tuple[str, dict[str, Any]]] = {
    "openai-codex": ("_try_refresh_codex_client_credentials", {"force": False}),
    "nous": ("_try_refresh_nous_client_credentials", {"force": False}),
    "anthropic": ("_try_refresh_anthropic_client_credentials", {}),
}


def _session_matches_home(rec: Any, owner_home_key: Optional[str]) -> bool:
    if not owner_home_key:
        return True
    rec_home = rec.get("profile_home") if isinstance(rec, dict) else getattr(rec, "profile_home", None)
    if not rec_home:
        return True
    try:
        from hermes_constants import hermes_home_key

        return hermes_home_key(Path(rec_home)) == owner_home_key
    except (OSError, TypeError, ValueError):
        return False


def _collect_authority_agents(owner_home_key: Optional[str]) -> list[Any]:
    """Snapshot resident agents from the canonical gateway authority runner cache."""
    authority = globals().get("_authority")
    runner = getattr(authority, "_runner", None) if authority is not None else None
    cache = getattr(runner, "_agent_cache", None) if runner is not None else None
    if not isinstance(cache, dict):
        return []
    cache_lock = getattr(runner, "_agent_cache_lock", None)
    if cache_lock is not None:
        with cache_lock:
            entries = list(cache.values())
    else:
        entries = list(cache.values())
    agents: list[Any] = []
    for entry in entries:
        agent = getattr(entry, "agent", None) if not isinstance(entry, dict) else entry.get("agent")
        if agent is None:
            continue
        if owner_home_key:
            agent_home = getattr(agent, "_hermes_home", None) or getattr(entry, "profile_home", None)
            if agent_home:
                try:
                    from hermes_constants import hermes_home_key

                    if hermes_home_key(Path(agent_home)) != owner_home_key:
                        continue
                except (OSError, TypeError, ValueError):
                    continue
        agents.append(agent)
    return agents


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
    seen_ids: set[int] = set()
    sessions_lock = globals().get("_sessions_lock")
    if sessions_lock is not None:
        with sessions_lock:
            sessions = list(globals().get("_sessions", {}).values())
    else:
        sessions = list(globals().get("_sessions", {}).values())

    candidates: list[Any] = []
    for rec in sessions:
        if not _session_matches_home(rec, owner_key):
            continue
        agent = rec.get("agent") if isinstance(rec, dict) else getattr(rec, "agent", None)
        if agent is not None:
            candidates.append(agent)
    candidates.extend(_collect_authority_agents(owner_key))

    for agent in candidates:
        if id(agent) in seen_ids:
            continue
        seen_ids.add(id(agent))
        agent_provider = str(getattr(agent, "provider", "") or "").strip().lower()
        if agent_provider != slug:
            continue
        refresher = getattr(agent, method_name, None)
        if not callable(refresher):
            continue
        try:
            if refresher(**kwargs):
                swapped += 1
        except Exception:
            logger.warning("Live session hot-swap failed for %s", slug, exc_info=True)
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
                # Stdio-only gateway (no live websocket transports): only launch home uses global stdout.
                if owner_key == launch_key:
                    _broadcast_global_event("provider.auth.changed", payload)
                return
            recipients: list[Any] = []
            for peer in peers:
                if getattr(peer, "host_scoped", False):
                    recipients.append(peer)
                elif bound := getattr(peer, "skin_home", None):
                    if hermes_home_key(Path(bound)) == owner_key:
                        recipients.append(peer)
                elif owner_key == launch_key:
                    recipients.append(peer)
            if not recipients:
                return
            frame = event_frame("provider.auth.changed", "", payload)
            for peer in recipients:
                try:
                    peer.write(frame)
                except Exception:
                    logger.debug("Peer write failed for provider.auth.changed", exc_info=True)
            return
        if owner_key == launch_key:
            _broadcast_global_event("provider.auth.changed", payload)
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

    _ensure_monitor_started()
    try:
        items = snapshot_provider_auth_health()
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
