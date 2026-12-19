"""JSON-RPC handlers and live-session hot-swap for OAuth provider auth health.

Exposes ``provider.auth.status`` and ``provider.auth.refresh`` and forwards
``ProviderAuthHealth`` transitions onto the gateway global event stream as
``provider.auth.changed``. Bodies are rebound onto server.py's globals
(``method_ctx.bind_module``).
"""

from __future__ import annotations

import logging
import threading
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    def _ok(rid: Any, result: dict) -> dict: ...
    def _err(rid: Any, code: int, message: str, data: Any = None) -> dict: ...
    def _broadcast_global_event(event: str, payload: dict | None = None, *, skip: Any = frozenset()) -> None: ...

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped

_AUTH_HEALTH_ERR = 5410
_listener_started = threading.Event()
logger = logging.getLogger(__name__)


def _hot_swap_live_sessions(provider: str) -> int:
    """Refresh cached auth clients on open sessions bound to *provider* so they recover in place."""
    slug = (provider or "").strip().lower()
    if not slug:
        return 0
    swapped = 0
    sessions = list(globals().get("_sessions", {}).values())
    for rec in sessions:
        agent = getattr(rec, "agent", None)
        if agent is None:
            continue
        agent_provider = str(getattr(agent, "provider", "") or "").strip().lower()
        if agent_provider != slug:
            continue
        if slug == "anthropic":
            refresher = getattr(agent, "_refresh_anthropic_credentials_if_needed", None)
            if callable(refresher):
                with suppress(Exception):
                    if refresher(after_401=False):
                        swapped += 1
        elif slug in ("openai-codex", "nous"):
            refresher = getattr(agent, "_refresh_managed_auth_if_needed", None)
            if callable(refresher):
                with suppress(Exception):
                    if refresher():
                        swapped += 1
        if hasattr(agent, "_credentials_terminal"):
            with suppress(Exception):
                agent._credentials_terminal = False
    return swapped


def _ensure_monitor_started() -> None:
    if _listener_started.is_set():
        return
    _listener_started.set()
    from hermes_cli.provider_auth_monitor import register_health_listener, start_provider_auth_monitor

    def _on_health(health: Any) -> None:
        if health.status.value == "healthy":
            _hot_swap_live_sessions(health.provider)
        _broadcast_global_event("provider.auth.changed", health.to_payload())

    register_health_listener(_on_health)
    start_provider_auth_monitor()


@method("provider.auth.status")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from hermes_cli.provider_auth_monitor import snapshot_provider_auth_health

    _ensure_monitor_started()
    profile = params.get("profile")
    try:
        items = snapshot_provider_auth_health(profile=profile if isinstance(profile, str) else None)
        return _ok(rid, {"providers": [item.to_payload() for item in items]})
    except Exception as exc:
        logger.debug("provider.auth.status failed", exc_info=True)
        return _err(rid, _AUTH_HEALTH_ERR, str(exc))


@method("provider.auth.refresh")
@_profile_scoped
def _(rid, params: dict) -> dict:
    from hermes_cli.provider_auth_health import AuthHealthStatus
    from hermes_cli.provider_auth_monitor import report_provider_auth_restored

    _ensure_monitor_started()
    provider = str(params.get("provider") or "").strip().lower()
    if not provider:
        return _err(rid, 4002, "provider is required")
    profile = params.get("profile")
    try:
        health = report_provider_auth_restored(
            provider,
            newly_minted=False,
            profile=profile if isinstance(profile, str) else None,
        )
        if health.status == AuthHealthStatus.HEALTHY:
            _hot_swap_live_sessions(provider)
        return _ok(rid, {"health": health.to_payload()})
    except Exception as exc:
        logger.debug("provider.auth.refresh failed for %s", provider, exc_info=True)
        return _err(rid, _AUTH_HEALTH_ERR, str(exc))


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _registry.names()
