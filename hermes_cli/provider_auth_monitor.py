"""Live OAuth provider auth-health monitor: proactive keepalive, file-mtime watch, and 401 hooks.

Single owner of per-(home, provider) ``ProviderAuthHealth`` transitions. Surfaces subscribe via
``register_health_listener`` so the gateway broadcasts ``provider.auth.changed`` once per actual
state transition without Layer 2 importing Layer 4.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.provider_auth_health import (
    WATCHED_OAUTH_PROVIDERS,
    AuthHealthStatus,
    ProviderAuthHealth,
    StaleReason,
    evaluate_provider_auth_health,
    make_health,
    verify_and_restore_provider_auth,
)

logger = logging.getLogger(__name__)

HealthListener = Callable[[ProviderAuthHealth], None]

_POLL_INTERVAL_SECONDS = 2.0
_PROACTIVE_CHECK_INTERVAL_SECONDS = 120.0

_state_lock = threading.Lock()
_health_by_key: dict[tuple[str, str], ProviderAuthHealth] = {}
_listeners: list[HealthListener] = []
_monitor_stop = threading.Event()
_monitor_thread: Optional[threading.Thread] = None


def _current_home_key() -> str:
    from hermes_constants import get_hermes_home

    return str(get_hermes_home().resolve())


def _current_profile_name() -> Optional[str]:
    try:
        from hermes_cli.profiles import get_active_profile

        name = get_active_profile()
        return name if name and name != "default" else None
    except Exception:
        logger.debug("Could not resolve active profile name", exc_info=True)
        return None


def _store_files_mtime(home: Path) -> tuple[float, float, float]:
    def _mtime(path: Path) -> float:
        try:
            return os.stat(path).st_mtime
        except OSError:
            return 0.0

    return (
        _mtime(home / "auth.json"),
        _mtime(home / ".anthropic_oauth.json"),
        _mtime(Path.home() / ".claude" / ".credentials.json"),
    )


def register_health_listener(listener: HealthListener) -> Callable[[], None]:
    """Subscribe to ``ProviderAuthHealth`` transitions; returns an unsubscribe callback."""
    with _state_lock:
        if listener not in _listeners:
            _listeners.append(listener)

    def _unsubscribe() -> None:
        with _state_lock:
            if listener in _listeners:
                _listeners.remove(listener)

    return _unsubscribe


def _publish_if_changed(home_key: str, health: ProviderAuthHealth, *, force: bool = False) -> bool:
    key = (home_key, health.provider)
    with _state_lock:
        prev = _health_by_key.get(key)
        same = (
            prev is not None
            and prev.status == health.status
            and prev.reason == health.reason
            and prev.detail == health.detail
        )
        if same and not force:
            return False
        _health_by_key[key] = health
        listeners = list(_listeners)
    for cb in listeners:
        try:
            cb(health)
        except Exception:
            logger.debug("Provider auth health listener failed", exc_info=True)
    return True


def snapshot_provider_auth_health(*, profile: Optional[str] = None) -> list[ProviderAuthHealth]:
    """Return current health for all watched OAuth providers (evaluating lazily if unseen)."""
    home_key = _current_home_key()
    prof = profile if profile is not None else _current_profile_name()
    results: list[ProviderAuthHealth] = []
    for provider in WATCHED_OAUTH_PROVIDERS:
        with _state_lock:
            cached = _health_by_key.get((home_key, provider))
        if cached is None:
            cached = evaluate_provider_auth_health(provider, attempt_refresh=False, profile=prof)
            with _state_lock:
                _health_by_key[(home_key, provider)] = cached
        if cached.status != AuthHealthStatus.ABSENT:
            results.append(cached)
    return results


def report_provider_auth_failure(
    provider: str,
    detail: str = "",
    *,
    reason: StaleReason = StaleReason.API_REJECTED_401,
    profile: Optional[str] = None,
) -> ProviderAuthHealth:
    """Immediately flip *provider* to STALE (called on live 401 / terminal auth failure)."""
    slug = (provider or "").strip().lower()
    prof = profile if profile is not None else _current_profile_name()
    health = make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=detail, profile=prof)
    _publish_if_changed(_current_home_key(), health)
    return health


def notify_auth_surface_failure(error_surface: Optional[dict], error_detail: object = "") -> None:
    """Flag OAuth staleness immediately when a turn fails with an OAuth auth descriptor."""
    if not isinstance(error_surface, dict):
        return
    if error_surface.get("layer") != "auth" or error_surface.get("auth_kind") != "oauth":
        return
    provider = str(error_surface.get("provider") or "").strip().lower()
    if provider not in WATCHED_OAUTH_PROVIDERS:
        return
    try:
        report_provider_auth_failure(provider, str(error_detail or "").strip())
    except Exception:
        logger.debug("Failed to record OAuth surface failure for %s", provider, exc_info=True)


def report_provider_auth_restored(
    provider: str,
    *,
    newly_minted: bool = True,
    profile: Optional[str] = None,
) -> ProviderAuthHealth:
    """Verify/restore *provider* and broadcast its new health across all listeners."""
    slug = (provider or "").strip().lower()
    prof = profile if profile is not None else _current_profile_name()
    health = verify_and_restore_provider_auth(slug, newly_minted=newly_minted, profile=prof)
    _publish_if_changed(_current_home_key(), health, force=(health.status == AuthHealthStatus.HEALTHY))
    return health


def _evaluate_all_once(*, attempt_refresh: bool) -> None:
    from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed

    with launch_profile_scope_if_multiplexed():
        home_key = _current_home_key()
        prof = _current_profile_name()
        for provider in WATCHED_OAUTH_PROVIDERS:
            try:
                health = evaluate_provider_auth_health(provider, attempt_refresh=attempt_refresh, profile=prof)
                with _state_lock:
                    prev = _health_by_key.get((home_key, provider))
                # Do not silently clear a live 401 rejection on a passive timer tick —
                # wait for a file change, fresh login, or explicit Refresh probe.
                if (
                    prev is not None
                    and prev.status == AuthHealthStatus.STALE
                    and prev.reason == StaleReason.API_REJECTED_401
                    and health.status == AuthHealthStatus.HEALTHY
                    and attempt_refresh
                ):
                    continue
                _publish_if_changed(home_key, health)
            except Exception:
                logger.debug("Provider auth monitor check failed for %s", provider, exc_info=True)


def _monitor_loop(stop_event: threading.Event) -> None:
    from hermes_constants import get_hermes_home

    last_mtimes: Optional[tuple[float, float, float]] = None
    last_proactive = 0.0
    while not stop_event.is_set():
        now = time.monotonic()
        try:
            current_mtimes = _store_files_mtime(get_hermes_home())
        except Exception:
            logger.debug("Could not stat credential files in monitor loop", exc_info=True)
            current_mtimes = (0.0, 0.0, 0.0)
        file_changed = last_mtimes is not None and current_mtimes != last_mtimes
        last_mtimes = current_mtimes

        if file_changed:
            # An external CLI or sibling process wrote or removed credentials: re-evaluate right away.
            from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed

            with launch_profile_scope_if_multiplexed():
                home_key = _current_home_key()
                prof = _current_profile_name()
                for provider in WATCHED_OAUTH_PROVIDERS:
                    health = evaluate_provider_auth_health(provider, attempt_refresh=False, profile=prof)
                    _publish_if_changed(home_key, health)
        elif now - last_proactive >= _PROACTIVE_CHECK_INTERVAL_SECONDS:
            last_proactive = now
            _evaluate_all_once(attempt_refresh=True)

        if stop_event.wait(_POLL_INTERVAL_SECONDS):
            return


def start_provider_auth_monitor() -> bool:
    """Start the background OAuth health monitor thread (idempotent)."""
    from agent.memory_provider import spawn_context_thread

    global _monitor_thread
    with _state_lock:
        if _monitor_thread is not None and _monitor_thread.is_alive():
            return False
        _monitor_stop.clear()
        _monitor_thread = spawn_context_thread(
            _monitor_loop,
            args=(_monitor_stop,),
            name="hermes-provider-auth-monitor",
        )
        _monitor_thread.start()
        return True


def stop_provider_auth_monitor() -> None:
    """Stop the background OAuth health monitor thread."""
    global _monitor_thread
    _monitor_stop.set()
    with _state_lock:
        thread = _monitor_thread
        _monitor_thread = None
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)


def reset_monitor_state_for_tests() -> None:
    """Clear cached health snapshots and listeners (test helper only)."""
    with _state_lock:
        _health_by_key.clear()
        _listeners.clear()
