"""Live OAuth provider auth-health monitor: proactive keepalive, file-mtime watch, and 401 hooks.

Single owner of per-(home, provider) ``ProviderAuthHealth`` transitions. Surfaces subscribe via
``register_health_listener`` so the gateway broadcasts ``provider.auth.changed`` once per actual
state transition without Layer 2 importing Layer 4.
"""

from __future__ import annotations

from collections import deque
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
    TransientAuthEvalError,
    evaluate_provider_auth_health,
    make_health,
    verify_and_restore_provider_auth,
)

logger = logging.getLogger(__name__)

HealthListener = Callable[[ProviderAuthHealth], None]

_POLL_INTERVAL_SECONDS = 2.0
_PROACTIVE_CHECK_INTERVAL_SECONDS = 120.0

_state_lock = threading.Lock()
_notify_lock = threading.Lock()
_notify_queue: deque[tuple[Path, ProviderAuthHealth, list[HealthListener]]] = deque()
_health_by_key: dict[tuple[str, str], ProviderAuthHealth] = {}
_rejected_fp_by_key: dict[tuple[str, str], str] = {}
_watched_homes: dict[str, Path] = {}
_listeners: list[HealthListener] = []
_monitor_stop: Optional[threading.Event] = None
_monitor_thread: Optional[threading.Thread] = None


def _current_home_path() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home().resolve()


def _home_key_and_profile(home: Optional[Path] = None) -> tuple[str, Optional[str]]:
    from hermes_constants import hermes_home_key, profile_name_for_home

    target = home.resolve() if home is not None else _current_home_path()
    key = hermes_home_key(target)
    prof = profile_name_for_home(target)
    return key, (prof if prof and prof != "default" else None)


def _register_watched_home(home: Optional[Path] = None) -> tuple[str, Optional[str]]:
    target = home.resolve() if home is not None else _current_home_path()
    key, prof = _home_key_and_profile(target)
    with _state_lock:
        _watched_homes[key] = target
    return key, prof


def _store_files_mtime(home: Path) -> tuple[float, float]:
    def _mtime(path: Path) -> float:
        try:
            return os.stat(path).st_mtime
        except OSError:
            return 0.0

    return (
        _mtime(home / "auth.json"),
        _mtime(home / ".anthropic_oauth.json"),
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


def _in_running_event_loop() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _drain_notify_queue() -> None:
    """Deliver queued listener notifications in exact commit order under each event's owning profile."""
    from agent.runtime_scope import bind_profile_scope

    with _notify_lock:
        while True:
            with _state_lock:
                if not _notify_queue:
                    return
                owner_home, health, listeners = _notify_queue.popleft()
            with bind_profile_scope(owner_home):
                for cb in listeners:
                    try:
                        cb(health)
                    except Exception:
                        logger.warning("Provider auth health listener failed", exc_info=True)


def _publish_if_changed(
    home_key: str,
    health: ProviderAuthHealth,
    *,
    force: bool = False,
    preserve_stale: bool = False,
    owner_home: Optional[Path] = None,
) -> bool:
    key = (home_key, health.provider)
    resolved_home = owner_home.resolve() if owner_home is not None else _current_home_path()
    rejected_fp = (
        _provider_cred_fingerprint(resolved_home, health.provider)
        if health.status == AuthHealthStatus.STALE and health.reason == StaleReason.API_REJECTED_401
        else None
    )
    with _state_lock:
        prev = _health_by_key.get(key)
        # On periodic timer ticks, never overwrite an unresolved live 401 with HEALTHY or ABSENT;
        # PROBE_UNREACHABLE is allowed to self-clear when the provider evaluates healthy.
        if (
            preserve_stale
            and prev is not None
            and prev.status == AuthHealthStatus.STALE
            and prev.reason == StaleReason.API_REJECTED_401
            and health.status in (AuthHealthStatus.HEALTHY, AuthHealthStatus.ABSENT)
        ):
            return False
        same = (
            prev is not None
            and prev.status == health.status
            and prev.reason == health.reason
            and prev.detail == health.detail
        )
        if same and not force:
            if rejected_fp is not None:
                _rejected_fp_by_key[key] = rejected_fp
            return False
        _health_by_key[key] = health
        if rejected_fp is not None:
            _rejected_fp_by_key[key] = rejected_fp
        elif health.status == AuthHealthStatus.HEALTHY:
            _rejected_fp_by_key.pop(key, None)
        listeners = list(_listeners)
        if listeners:
            _notify_queue.append((resolved_home, health, listeners))
    if listeners:
        if _in_running_event_loop():
            from agent.memory_provider import spawn_context_thread

            spawn_context_thread(_drain_notify_queue, name="hermes-auth-notify-drain").start()
        else:
            _drain_notify_queue()
    return True


def snapshot_provider_auth_health(*, profile: Optional[str] = None) -> list[ProviderAuthHealth]:
    """Return current health for all watched OAuth providers (evaluating lazily if unseen)."""
    del profile  # Always derive canonical profile from the bound hermes home.
    home_key, derived_prof = _register_watched_home()
    results: list[ProviderAuthHealth] = []
    for provider in WATCHED_OAUTH_PROVIDERS:
        key = (home_key, provider)
        with _state_lock:
            cached = _health_by_key.get(key)
        if cached is None:
            evaluated = evaluate_provider_auth_health(provider, attempt_refresh=False, profile=derived_prof)
            with _state_lock:
                # Atomic insert-if-absent so a concurrent live 401/restore is never overwritten.
                existing = _health_by_key.get(key)
                if existing is not None:
                    cached = existing
                else:
                    _health_by_key[key] = evaluated
                    cached = evaluated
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
    del profile  # Always derive canonical profile from the bound hermes home.
    slug = (provider or "").strip().lower()
    home_key, derived_prof = _register_watched_home()
    health = make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=detail, profile=derived_prof)
    _publish_if_changed(home_key, health)
    return health


def notify_auth_surface_failure(error_surface: Optional[dict], error_detail: object = "") -> None:
    """Flag OAuth staleness immediately when a turn fails with an OAuth auth descriptor."""
    del error_detail  # Never leak raw turn error text across clients; use bounded public copy.
    if not isinstance(error_surface, dict):
        return
    if error_surface.get("layer") != "auth" or error_surface.get("auth_kind") != "oauth":
        return
    provider = str(error_surface.get("provider") or "").strip().lower()
    if provider not in WATCHED_OAUTH_PROVIDERS:
        return
    try:
        from agent.turn_failure_copy import provider_label_for

        label = provider_label_for(provider) or provider
        report_provider_auth_failure(provider, f"{label} rejected the OAuth token. Sign in again.")
    except Exception:
        logger.warning("Failed to record OAuth surface failure for %s", provider, exc_info=True)


def notify_failed_turn_result(result: object) -> None:
    """Record an OAuth auth-surface failure once when a live turn result is first captured."""
    if not isinstance(result, dict) or not (result.get("failed") or result.get("completed") is False):
        return
    surface = result.get("error_surface")
    if not isinstance(surface, dict):
        try:
            from agent.error_surface import build_error_surface_from_result

            surface = build_error_surface_from_result(
                result,
                provider=str(result.get("provider") or ""),
                model=str(result.get("model") or ""),
            )
        except Exception:
            logger.debug("Failed to build error surface for auth health", exc_info=True)
            return
    if isinstance(surface, dict):
        notify_auth_surface_failure(surface)


def schedule_failed_turn_result_async(result: object) -> None:
    """Record a failed live turn's OAuth auth-surface off the gateway asyncio event loop."""
    if not isinstance(result, dict) or not (result.get("failed") or result.get("completed") is False):
        return
    from agent.memory_provider import spawn_context_thread

    def _run() -> None:
        try:
            notify_failed_turn_result(result)
        except Exception:
            logger.warning("Async failed-turn OAuth auth-surface notification failed", exc_info=True)

    spawn_context_thread(_run, name="hermes-auth-turn-failure").start()


def report_provider_auth_restored(
    provider: str,
    *,
    newly_minted: bool = True,
    profile: Optional[str] = None,
) -> ProviderAuthHealth:
    """Verify/restore *provider* and broadcast its new health across all listeners."""
    del profile  # Always derive canonical profile from the bound hermes home.
    slug = (provider or "").strip().lower()
    home_key, derived_prof = _register_watched_home()
    health = verify_and_restore_provider_auth(slug, newly_minted=newly_minted, profile=derived_prof)
    _publish_if_changed(home_key, health, force=(not newly_minted and health.status == AuthHealthStatus.HEALTHY))
    return health


def schedule_provider_auth_restored_async(provider: str, *, newly_minted: bool = True) -> None:
    """Notify health restoration off-thread so callers holding store locks never block on I/O."""
    from agent.memory_provider import spawn_context_thread

    with _state_lock:
        if not _listeners and not _health_by_key:
            return

    def _run() -> None:
        try:
            report_provider_auth_restored(provider, newly_minted=newly_minted)
        except Exception:
            logger.warning("Async provider auth restore notification failed for %s", provider, exc_info=True)

    spawn_context_thread(_run, name=f"hermes-auth-restored-{provider}").start()


def _evaluate_home_once(
    home: Path,
    *,
    attempt_refresh: bool,
    changed_providers: Optional[set[str]] = None,
) -> None:
    from agent.runtime_scope import bind_profile_scope

    try:
        home_key, prof = _home_key_and_profile(home)
        targets = tuple(p for p in WATCHED_OAUTH_PROVIDERS if changed_providers is None or p in changed_providers)
        with bind_profile_scope(home):
            for provider in targets:
                try:
                    health = evaluate_provider_auth_health(
                        provider,
                        attempt_refresh=attempt_refresh,
                        profile=prof,
                        raise_on_transient=True,
                    )
                    _publish_if_changed(
                        home_key,
                        health,
                        preserve_stale=(changed_providers is None),
                        owner_home=home,
                    )
                except TransientAuthEvalError:
                    # Keep prior state (including PROBE_UNREACHABLE or API_REJECTED_401) on transient errors.
                    continue
                except Exception:
                    logger.warning("Provider auth monitor check failed for %s", provider, exc_info=True)
    except Exception:
        logger.warning("Provider auth monitor home scope failed for %s", home, exc_info=True)


def _evaluate_all_once(*, attempt_refresh: bool) -> None:
    with _state_lock:
        homes = list(_watched_homes.values())
    if not homes:
        homes = [_current_home_path()]
    for home in homes:
        _evaluate_home_once(home, attempt_refresh=attempt_refresh)


_CREDENTIAL_MATERIAL_KEYS = (
    "id",
    "access_token",
    "refresh_token",
    "id_token",
    "expires_at",
    "expires_at_ms",
    "auth_type",
    "source",
)


def _credential_material_from_provider(provider_state: object) -> Optional[dict[str, object]]:
    if not isinstance(provider_state, dict):
        return None
    out: dict[str, object] = {}
    tokens = provider_state.get("tokens")
    if isinstance(tokens, dict):
        out["tokens"] = {k: tokens.get(k) for k in _CREDENTIAL_MATERIAL_KEYS if k in tokens}
    for k in _CREDENTIAL_MATERIAL_KEYS:
        if k in provider_state:
            out[k] = provider_state.get(k)
    return out


def _credential_material_from_pool(pool_rows: object) -> list[dict[str, object]]:
    if not isinstance(pool_rows, list):
        return []
    out: list[dict[str, object]] = []
    for row in pool_rows:
        if isinstance(row, dict):
            out.append({k: row.get(k) for k in _CREDENTIAL_MATERIAL_KEYS if k in row})
    return out


def _provider_auth_json_fingerprint(home: Path, provider: str) -> str:
    """Fingerprint only credential material for *provider* (excluding bookkeeping like ``last_status``)."""
    import hashlib
    import json

    try:
        raw = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            return ""
        providers = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
        pools = raw.get("credential_pool") if isinstance(raw.get("credential_pool"), dict) else {}
        slice_obj = {
            "provider": _credential_material_from_provider(providers.get(provider)),
            "pool": _credential_material_from_pool(pools.get(provider)),
        }
        encoded = json.dumps(slice_obj, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    except (OSError, ValueError, TypeError):
        return ""


def _provider_anthropic_oauth_fingerprint(home: Path) -> str:
    """Fingerprint credential material in ``.anthropic_oauth.json``."""
    import hashlib
    import json

    try:
        raw = json.loads((home / ".anthropic_oauth.json").read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            return ""
        material = {k: raw.get(k) for k in ("accessToken", "refreshToken", "expiresAt") if k in raw}
        return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    except (OSError, ValueError, TypeError):
        return ""


def _provider_cred_fingerprint(home: Path, provider: str) -> str:
    """Combined credential-material fingerprint for *provider* under *home*."""
    base = _provider_auth_json_fingerprint(home, provider)
    if provider == "anthropic":
        return f"{base}|{_provider_anthropic_oauth_fingerprint(home)}"
    return base


def _monitor_loop(stop_event: threading.Event) -> None:
    last_mtimes_by_home: dict[str, tuple[float, float]] = {}
    last_fp_by_home_provider: dict[tuple[str, str], str] = {}
    last_proactive_by_home: dict[str, float] = {}
    while not stop_event.is_set():
        now = time.monotonic()
        with _state_lock:
            homes = dict(_watched_homes)
        if not homes:
            default_home = _current_home_path()
            key, _ = _register_watched_home(default_home)
            homes = {key: default_home}

        for home_key, home in homes.items():
            if stop_event.is_set():
                return
            try:
                current_mtimes = _store_files_mtime(home)
            except Exception:
                logger.debug("Could not stat credential files for %s", home_key, exc_info=True)
                continue
            prev_mtimes = last_mtimes_by_home.get(home_key)
            last_mtimes_by_home[home_key] = current_mtimes
            if prev_mtimes is None:
                for p in WATCHED_OAUTH_PROVIDERS:
                    last_fp_by_home_provider[(home_key, p)] = _provider_cred_fingerprint(home, p)
            elif current_mtimes != prev_mtimes:
                changed: set[str] = set()
                for p in WATCHED_OAUTH_PROVIDERS:
                    fp = _provider_cred_fingerprint(home, p)
                    if fp != last_fp_by_home_provider.get((home_key, p), ""):
                        last_fp_by_home_provider[(home_key, p)] = fp
                        with _state_lock:
                            rejected_fp = _rejected_fp_by_key.get((home_key, p))
                        # Only clear an active 401 when credentials actually moved past the rejected version.
                        if rejected_fp is None or fp != rejected_fp:
                            changed.add(p)
                if changed:
                    _evaluate_home_once(home, attempt_refresh=False, changed_providers=changed)
            if now - last_proactive_by_home.get(home_key, 0.0) >= _PROACTIVE_CHECK_INTERVAL_SECONDS:
                last_proactive_by_home[home_key] = now
                _evaluate_home_once(home, attempt_refresh=True)

        if stop_event.wait(_POLL_INTERVAL_SECONDS):
            return


def start_provider_auth_monitor() -> bool:
    """Start the background OAuth health monitor thread (idempotent)."""
    from agent.memory_provider import spawn_context_thread

    global _monitor_thread, _monitor_stop
    with _state_lock:
        if _monitor_thread is not None and _monitor_thread.is_alive():
            return False
        stop_event = threading.Event()
        _monitor_stop = stop_event
        _monitor_thread = spawn_context_thread(
            _monitor_loop,
            args=(stop_event,),
            name="hermes-provider-auth-monitor",
        )
        _monitor_thread.start()
        return True


def stop_provider_auth_monitor() -> None:
    """Stop the background OAuth health monitor thread."""
    global _monitor_thread, _monitor_stop
    with _state_lock:
        stop_event = _monitor_stop
        thread = _monitor_thread
        _monitor_stop = None
        _monitor_thread = None
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)


def reset_monitor_state_for_tests() -> None:
    """Clear cached health snapshots, watched homes, and listeners (test helper only)."""
    with _state_lock:
        _health_by_key.clear()
        _rejected_fp_by_key.clear()
        _notify_queue.clear()
        _watched_homes.clear()
        _listeners.clear()
