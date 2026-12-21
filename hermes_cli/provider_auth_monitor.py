"""Live OAuth provider auth-health monitor: proactive keepalive, file-signature watch, and 401 hooks.

Single owner of per-(home, provider) ``ProviderAuthHealth`` transitions. Surfaces subscribe via
``register_health_listener`` so the gateway broadcasts ``provider.auth.changed`` once per actual
state transition without Layer 2 importing Layer 4.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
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

_state_lock = threading.Lock()
_notify_lock = threading.Lock()
_notify_queue: deque[tuple[Path, ProviderAuthHealth, list[HealthListener]]] = deque()
_health_by_key: dict[tuple[str, str], ProviderAuthHealth] = {}
_rejected_fp_by_key: dict[tuple[str, str], str] = {}
_state_rev_by_key: dict[tuple[str, str], int] = {}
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
    prof = profile_name_for_home(target)
    return hermes_home_key(target), (prof if prof and prof != "default" else None)


def _register_watched_home(home: Optional[Path] = None) -> tuple[str, Optional[str]]:
    target = home.resolve() if home is not None else _current_home_path()
    key, prof = _home_key_and_profile(target)
    with _state_lock:
        _watched_homes[key] = target
    return key, prof


def _store_files_signature(home: Path) -> tuple[object, object]:
    from utils.files import file_signature

    def _sig(path: Path) -> object:
        try:
            return file_signature(os.stat(path))
        except OSError:
            return None

    return _sig(home / "auth.json"), _sig(home / ".anthropic_oauth.json")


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
    expected_rev: Optional[int] = None,
    owner_home: Optional[Path] = None,
) -> bool:
    key = (home_key, health.provider)
    resolved_home = owner_home.resolve() if owner_home is not None else _current_home_path()
    is_401 = health.status == AuthHealthStatus.STALE and health.reason == StaleReason.API_REJECTED_401
    rejected_fp = _provider_cred_fingerprint(resolved_home, health.provider) if is_401 else None

    with _state_lock:
        prev = _health_by_key.get(key)
        cur_rev = _state_rev_by_key.get(key, 0)
        # If a newer rejection landed while this evaluation/verify was in flight, never overwrite it.
        if (
            expected_rev is not None
            and cur_rev != expected_rev
            and prev is not None
            and prev.status == AuthHealthStatus.STALE
            and prev.reason == StaleReason.API_REJECTED_401
            and not is_401
        ):
            return False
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
        if is_401:
            _state_rev_by_key[key] = cur_rev + 1
            if rejected_fp is not None:
                _rejected_fp_by_key[key] = rejected_fp
        if same and not force:
            return False
        _health_by_key[key] = health
        if not is_401:
            _state_rev_by_key[key] = cur_rev + 1
            if health.status == AuthHealthStatus.HEALTHY:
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


def snapshot_provider_auth_health() -> list[ProviderAuthHealth]:
    """Return current health for all watched OAuth providers (evaluating lazily if unseen)."""
    home_key, derived_prof = _register_watched_home()
    results: list[ProviderAuthHealth] = []
    for provider in WATCHED_OAUTH_PROVIDERS:
        key = (home_key, provider)
        with _state_lock:
            cached = _health_by_key.get(key)
        if cached is None:
            evaluated = evaluate_provider_auth_health(provider, attempt_refresh=False, profile=derived_prof)
            with _state_lock:
                cached = _health_by_key.setdefault(key, evaluated)
        if cached.status != AuthHealthStatus.ABSENT:
            results.append(cached)
    return results


def report_provider_auth_failure(
    provider: str,
    detail: str = "",
    *,
    reason: StaleReason = StaleReason.API_REJECTED_401,
) -> ProviderAuthHealth:
    """Immediately flip *provider* to STALE (called on live 401 / terminal auth failure)."""
    slug = (provider or "").strip().lower()
    home_key, derived_prof = _register_watched_home()
    health = make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=detail, profile=derived_prof)
    _publish_if_changed(home_key, health)
    return health


def notify_auth_surface_failure(error_surface: Optional[dict]) -> None:
    """Flag OAuth staleness immediately when a turn fails with an OAuth auth descriptor."""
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


def report_provider_auth_restored(provider: str) -> ProviderAuthHealth:
    """Verify/restore *provider* and broadcast its new health across all listeners.

    If a newer state transition (e.g. a live 401) landed while verification was
    in flight, the revision guard rejects the stale result and this function
    returns the committed health record instead of the rejected probe result.
    """
    slug = (provider or "").strip().lower()
    home_key, derived_prof = _register_watched_home()
    state_key = (home_key, slug)
    with _state_lock:
        rev_before = _state_rev_by_key.get(state_key, 0)
    health = verify_and_restore_provider_auth(slug, profile=derived_prof)
    published = _publish_if_changed(
        home_key,
        health,
        force=(health.status == AuthHealthStatus.HEALTHY),
        expected_rev=rev_before,
    )
    if not published:
        with _state_lock:
            committed = _health_by_key.get(state_key)
        if committed is not None:
            return committed
    return health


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
                with _state_lock:
                    rev_before = _state_rev_by_key.get((home_key, provider), 0)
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
                        expected_rev=rev_before,
                        owner_home=home,
                    )
                except TransientAuthEvalError:
                    continue
                except Exception:
                    logger.warning("Provider auth monitor check failed for %s", provider, exc_info=True)
    except Exception:
        logger.warning("Provider auth monitor home scope failed for %s", home, exc_info=True)


def _extract_material(obj: object) -> Optional[dict[str, object]]:
    if not isinstance(obj, dict):
        return None
    out: dict[str, object] = {k: obj.get(k) for k in _CREDENTIAL_MATERIAL_KEYS if k in obj}
    tokens = obj.get("tokens")
    if isinstance(tokens, dict):
        out["tokens"] = {k: tokens.get(k) for k in _CREDENTIAL_MATERIAL_KEYS if k in tokens}
    return out


def _sha256_json(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _all_provider_fingerprints(home: Path) -> dict[str, str]:
    """Parse ``auth.json`` and ``.anthropic_oauth.json`` once and fingerprint each watched provider."""
    auth_raw: dict[str, object] = {}
    try:
        parsed = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))
        if isinstance(parsed, dict):
            auth_raw = parsed
    except (OSError, ValueError, TypeError):
        pass

    raw_providers = auth_raw.get("providers")
    providers_map: dict[str, object] = raw_providers if isinstance(raw_providers, dict) else {}
    raw_pools = auth_raw.get("credential_pool")
    pools_map: dict[str, object] = raw_pools if isinstance(raw_pools, dict) else {}

    ant_fp = ""
    try:
        raw_ant = json.loads((home / ".anthropic_oauth.json").read_text(encoding="utf-8-sig"))
        if isinstance(raw_ant, dict):
            ant_fp = _sha256_json({k: raw_ant.get(k) for k in ("accessToken", "refreshToken", "expiresAt") if k in raw_ant})
    except (OSError, ValueError, TypeError):
        pass

    out: dict[str, str] = {}
    for provider in WATCHED_OAUTH_PROVIDERS:
        pool_rows = pools_map.get(provider)
        base = _sha256_json({
            "provider": _extract_material(providers_map.get(provider)),
            "pool": [
                {k: row.get(k) for k in _CREDENTIAL_MATERIAL_KEYS if k in row}
                for row in (pool_rows if isinstance(pool_rows, list) else [])
                if isinstance(row, dict)
            ],
        }) if auth_raw else ""
        out[provider] = f"{base}|{ant_fp}" if provider == "anthropic" else base
    return out


def _provider_cred_fingerprint(home: Path, provider: str) -> str:
    return _all_provider_fingerprints(home).get(provider, "")


def _monitor_loop(stop_event: threading.Event) -> None:
    last_sigs_by_home: dict[str, tuple[object, object]] = {}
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
                current_sig = _store_files_signature(home)
            except Exception:
                logger.debug("Could not stat credential files for %s", home_key, exc_info=True)
                continue
            prev_sig = last_sigs_by_home.get(home_key)
            last_sigs_by_home[home_key] = current_sig
            if prev_sig is None or current_sig != prev_sig:
                fps = _all_provider_fingerprints(home)
                changed: set[str] = set()
                for p, fp in fps.items():
                    prev_fp = last_fp_by_home_provider.get((home_key, p))
                    last_fp_by_home_provider[(home_key, p)] = fp
                    with _state_lock:
                        rejected_fp = _rejected_fp_by_key.get((home_key, p))
                    if prev_sig is None:
                        # Re-login before the first poll: clear active 401 if credentials already moved past rejected_fp.
                        if rejected_fp is not None and fp != rejected_fp:
                            changed.add(p)
                    elif fp != (prev_fp or "") and (rejected_fp is None or fp != rejected_fp):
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
        _state_rev_by_key.clear()
        _notify_queue.clear()
        _watched_homes.clear()
        _listeners.clear()
