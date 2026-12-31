"""Live OAuth provider auth-health monitor: proactive keepalive, file-signature watch, and 401 hooks."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.config_backend import ConfigBackendUnavailable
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
_MATERIAL_KEYS = ("id", "access_token", "refresh_token", "id_token", "expires_at", "expires_at_ms", "auth_type", "source")


@dataclass(slots=True)
class _KeySlot:
    """Single atomic per-(home, provider) state cell: eliminates multi-dict drift."""

    health: Optional[ProviderAuthHealth] = None
    rejected_fp: Optional[str] = None
    rev: int = 0
    verified_rev: int = 0
    verify_lock: threading.RLock = field(default_factory=threading.RLock)


_state_lock = threading.Lock()
_notify_lock = threading.Lock()
_notify_queue: deque[tuple[Path, ProviderAuthHealth, list[HealthListener]]] = deque()
_slots: dict[tuple[str, str], _KeySlot] = {}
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


def _retire_profile_slot(
    provider: str, home_key: str, profile: Optional[str], home: Path, root_key: str, root_home: Path
) -> None:
    """Withdraw a profile's own stale payload once its login became root's: it no longer owns it."""
    with _state_lock:
        slot = _slots.get((home_key, provider))
        prev = slot.health if slot is not None else None
    if prev is None or prev.status == AuthHealthStatus.ABSENT:
        return
    _publish_if_changed(
        home_key, make_health(provider, AuthHealthStatus.ABSENT, profile=profile), owner_home=home
    )
    with _state_lock:
        root_slot = _slots.get((root_key, provider))
        replacement = root_slot.health if root_slot is not None else None
    if replacement is not None and replacement.status != AuthHealthStatus.ABSENT:
        # The withdrawing profile would otherwise lose its warning without root's replacement.
        _publish_if_changed(root_key, replacement, force=True, owner_home=root_home)


def _health_owner(
    provider: str, home_key: str, profile: Optional[str], home: Path
) -> tuple[str, Optional[str], Path]:
    """Identity to publish *provider*'s health under while *home* is bound.

    A named profile with no login of its own shows root's through the root fallback, and root owns
    that one login's lifecycle: report it once under root instead of once per borrowing profile.
    """
    if not profile:
        return home_key, profile, home
    if provider == "anthropic" and (home / ".anthropic_oauth.json").is_file():
        return home_key, profile, home
    from hermes_cli.login_inheritance import login_inherited_from_root, root_auth_file_path

    if not login_inherited_from_root(provider):
        return home_key, profile, home
    root_auth = root_auth_file_path()
    assert root_auth is not None  # an inherited login means the root store exists
    root_home = root_auth.parent
    root_key = _register_watched_home(root_home)[0]
    _retire_profile_slot(provider, home_key, profile, home, root_key, root_home)
    return root_key, None, root_home


def _owner_scope(owner_key: str, home_key: str, owner_home: Path):
    """Bind root's scope when *owner_key* redirected away from the profile being evaluated."""
    if owner_key == home_key:
        return nullcontext()
    from agent.runtime_scope import bind_profile_scope

    return bind_profile_scope(owner_home)


def _store_files_signature(home: Path) -> tuple[object, object]:
    from utils.files import file_signature

    def _sig(p: Path) -> object:
        try:
            return file_signature(os.stat(p))
        except OSError:
            return None

    return _sig(home / "auth.json"), _sig(home / ".anthropic_oauth.json")


def register_health_listener(listener: HealthListener) -> Callable[[], None]:
    with _state_lock:
        if listener not in _listeners:
            _listeners.append(listener)

    def _unsubscribe() -> None:
        with _state_lock:
            if listener in _listeners:
                _listeners.remove(listener)

    return _unsubscribe


def _drain_notify_queue() -> None:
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
                    except ConfigBackendUnavailable as exc:
                        logger.warning("Provider auth health listener config unavailable: %s", exc)
                    except Exception:
                        logger.warning("Provider auth health listener failed", exc_info=True)


def _in_running_event_loop() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _is_live_401(h: Optional[ProviderAuthHealth]) -> bool:
    return h is not None and h.status == AuthHealthStatus.STALE and h.reason == StaleReason.API_REJECTED_401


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
    is_401 = _is_live_401(health)
    rejected_fp = _all_provider_fingerprints(resolved_home).get(health.provider, "") if is_401 else None

    with _state_lock:
        slot = _slots.setdefault(key, _KeySlot())
        prev = slot.health
        # A completed manual verification supersedes pending checks, not fresh live turn failures.
        if expected_rev is not None and expected_rev < slot.verified_rev:
            return False
        if expected_rev is not None and slot.rev != expected_rev and _is_live_401(prev) and not is_401:
            return False
        has_active_rejection = _is_live_401(prev) or (
            prev is not None
            and prev.status == AuthHealthStatus.STALE
            and prev.reason == StaleReason.PROBE_UNREACHABLE
            and slot.rejected_fp is not None
        )
        if preserve_stale and has_active_rejection and health.status in (AuthHealthStatus.HEALTHY, AuthHealthStatus.ABSENT):
            return False
        same = prev is not None and prev.status == health.status and prev.reason == health.reason and prev.detail == health.detail
        if is_401:
            slot.rev += 1
            if rejected_fp is not None:
                slot.rejected_fp = rejected_fp
        if same and not force:
            return False
        slot.health = health
        if not is_401:
            slot.rev += 1
            if health.status == AuthHealthStatus.HEALTHY:
                slot.rejected_fp = None
                if force:
                    slot.verified_rev = slot.rev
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
    home = _current_home_path()
    home_key, prof = _register_watched_home(home)
    out: list[ProviderAuthHealth] = []
    for provider in WATCHED_OAUTH_PROVIDERS:
        owner_key, owner_prof, owner_home = _health_owner(provider, home_key, prof, home)
        key = (owner_key, provider)
        with _state_lock:
            cached = _slots[key].health if key in _slots else None
        if cached is None:
            with _owner_scope(owner_key, home_key, owner_home):
                evaluated = evaluate_provider_auth_health(provider, attempt_refresh=False, profile=owner_prof)
            with _state_lock:
                slot = _slots.setdefault(key, _KeySlot())
                if slot.health is None:
                    slot.health = evaluated
                cached = slot.health
        if cached.status != AuthHealthStatus.ABSENT:
            out.append(cached)
    return out


def report_provider_auth_failure(
    provider: str, detail: str = "", *, reason: StaleReason = StaleReason.API_REJECTED_401
) -> ProviderAuthHealth:
    slug = (provider or "").strip().lower()
    home = _current_home_path()
    home_key, prof = _register_watched_home(home)
    owner_key, owner_prof, owner_home = _health_owner(slug, home_key, prof, home)
    with _owner_scope(owner_key, home_key, owner_home):
        health = make_health(slug, AuthHealthStatus.STALE, reason=reason, detail=detail, profile=owner_prof)
    _publish_if_changed(owner_key, health, owner_home=owner_home)
    return health


def notify_auth_surface_failure(error_surface: Optional[dict]) -> None:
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
    except ConfigBackendUnavailable as exc:
        logger.warning("Config unavailable recording OAuth surface failure for %s: %s", provider, exc)
    except Exception:
        logger.warning("Failed to record OAuth surface failure for %s", provider, exc_info=True)


def notify_failed_turn_result(result: object) -> None:
    if not isinstance(result, dict) or not (result.get("failed") or result.get("completed") is False):
        return
    surface = result.get("error_surface")
    if not isinstance(surface, dict):
        try:
            from agent.error_surface import build_error_surface_from_result

            surface = build_error_surface_from_result(
                result, provider=str(result.get("provider") or ""), model=str(result.get("model") or "")
            )
        except ConfigBackendUnavailable as exc:
            logger.debug("Config unavailable building error surface for auth health: %s", exc)
            return
        except Exception:
            logger.debug("Failed to build error surface for auth health", exc_info=True)
            return
    if isinstance(surface, dict):
        notify_auth_surface_failure(surface)


def report_provider_auth_restored(provider: str) -> ProviderAuthHealth:
    slug = (provider or "").strip().lower()
    home = _current_home_path()
    home_key, prof = _register_watched_home(home)
    owner_key, owner_prof, owner_home = _health_owner(slug, home_key, prof, home)
    key = (owner_key, slug)
    with _state_lock:
        slot = _slots.setdefault(key, _KeySlot())
        verify_lock = slot.verify_lock
    with verify_lock:
        with _state_lock:
            rev_before = _slots[key].rev if key in _slots else 0
        with _owner_scope(owner_key, home_key, owner_home):
            health = verify_and_restore_provider_auth(slug, profile=owner_prof)
        if not _publish_if_changed(
            owner_key, health, force=(health.status == AuthHealthStatus.HEALTHY),
            expected_rev=rev_before, owner_home=owner_home,
        ):
            with _state_lock:
                committed = _slots[key].health if key in _slots else None
            if committed is not None:
                return committed
        return health


def _evaluate_home_once(home: Path, *, attempt_refresh: bool, changed_providers: Optional[set[str]] = None) -> None:
    from agent.runtime_scope import bind_profile_scope

    try:
        home_key, prof = _home_key_and_profile(home)
        targets = tuple(p for p in WATCHED_OAUTH_PROVIDERS if changed_providers is None or p in changed_providers)
        with bind_profile_scope(home):
            for provider in targets:
                try:
                    owner_key, owner_prof, owner_home = _health_owner(provider, home_key, prof, home)
                    key = (owner_key, provider)
                    with _state_lock:
                        rev_before = _slots[key].rev if key in _slots else 0
                    with _owner_scope(owner_key, home_key, owner_home):
                        health = evaluate_provider_auth_health(
                            provider, attempt_refresh=attempt_refresh, profile=owner_prof, raise_on_transient=True
                        )
                    _publish_if_changed(
                        owner_key, health,
                        preserve_stale=(changed_providers is None or owner_key != home_key),
                        expected_rev=rev_before, owner_home=owner_home,
                    )
                except TransientAuthEvalError:
                    continue
                except ConfigBackendUnavailable as exc:
                    logger.warning("Provider auth monitor config unavailable for %s: %s", provider, exc)
                    continue
                except Exception:
                    logger.warning("Provider auth monitor check failed for %s", provider, exc_info=True)
    except ConfigBackendUnavailable as exc:
        logger.warning("Provider auth monitor config unavailable for %s: %s", home, exc)
    except Exception:
        logger.warning("Provider auth monitor home scope failed for %s", home, exc_info=True)


def _sha256_json(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _read_json_dict(path: Path) -> dict[str, object]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _all_provider_fingerprints(home: Path) -> dict[str, str]:
    auth_raw = _read_json_dict(home / "auth.json")
    raw_p, raw_pools = auth_raw.get("providers"), auth_raw.get("credential_pool")
    providers_map: dict[str, object] = raw_p if isinstance(raw_p, dict) else {}
    pools_map: dict[str, object] = raw_pools if isinstance(raw_pools, dict) else {}
    ant_raw = _read_json_dict(home / ".anthropic_oauth.json")
    ant_fp = _sha256_json({k: ant_raw.get(k) for k in ("accessToken", "refreshToken", "expiresAt") if k in ant_raw}) if ant_raw else ""

    def _mat(obj: object) -> Optional[dict[str, object]]:
        if not isinstance(obj, dict):
            return None
        d: dict[str, object] = {k: obj.get(k) for k in _MATERIAL_KEYS if k in obj}
        if isinstance(toks := obj.get("tokens"), dict):
            d["tokens"] = {k: toks.get(k) for k in _MATERIAL_KEYS if k in toks}
        return d

    out: dict[str, str] = {}
    for p in WATCHED_OAUTH_PROVIDERS:
        rows = pools_map.get(p)
        base = _sha256_json({
            "provider": _mat(providers_map.get(p)),
            "pool": [{k: r.get(k) for k in _MATERIAL_KEYS if k in r} for r in (rows if isinstance(rows, list) else []) if isinstance(r, dict)],
        }) if auth_raw else ""
        out[p] = f"{base}|{ant_fp}" if p == "anthropic" else base
    return out


def _monitor_loop(stop_event: threading.Event) -> None:
    last_sigs: dict[str, tuple[object, object]] = {}
    last_fps: dict[tuple[str, str], str] = {}
    last_proactive: dict[str, float] = {}
    while not stop_event.is_set():
        now = time.monotonic()
        with _state_lock:
            homes = dict(_watched_homes)
        if not homes:
            default_home = _current_home_path()
            homes = {_register_watched_home(default_home)[0]: default_home}
        for home_key, home in homes.items():
            if stop_event.is_set():
                return
            try:
                sig = _store_files_signature(home)
            except ConfigBackendUnavailable as exc:
                logger.debug("Config unavailable reading credential-file state for %s: %s", home_key, exc)
                continue
            except Exception:
                logger.debug("Could not stat credential files for %s", home_key, exc_info=True)
                continue
            prev_sig = last_sigs.get(home_key)
            last_sigs[home_key] = sig
            if prev_sig is None or sig != prev_sig:
                changed: set[str] = set()
                for p, fp in _all_provider_fingerprints(home).items():
                    prev_fp = last_fps.get((home_key, p))
                    last_fps[(home_key, p)] = fp
                    with _state_lock:
                        rej = _slots[(home_key, p)].rejected_fp if (home_key, p) in _slots else None
                    if (prev_sig is None and rej is not None and fp != rej) or (
                        prev_sig is not None and fp != (prev_fp or "") and (rej is None or fp != rej)
                    ):
                        changed.add(p)
                if changed:
                    _evaluate_home_once(home, attempt_refresh=False, changed_providers=changed)
            if now - last_proactive.get(home_key, 0.0) >= _PROACTIVE_CHECK_INTERVAL_SECONDS:
                last_proactive[home_key] = now
                _evaluate_home_once(home, attempt_refresh=True)
        if stop_event.wait(_POLL_INTERVAL_SECONDS):
            return


def start_provider_auth_monitor() -> bool:
    from agent.memory_provider import spawn_context_thread

    global _monitor_thread, _monitor_stop
    with _state_lock:
        if _monitor_thread is not None and _monitor_thread.is_alive():
            return False
        stop_event = threading.Event()
        _monitor_stop = stop_event
        _monitor_thread = spawn_context_thread(_monitor_loop, args=(stop_event,), name="hermes-provider-auth-monitor")
        _monitor_thread.start()
        return True


def stop_provider_auth_monitor() -> None:
    global _monitor_thread, _monitor_stop
    with _state_lock:
        stop_event, thread = _monitor_stop, _monitor_thread
        _monitor_stop = _monitor_thread = None
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)


def reset_monitor_state_for_tests() -> None:
    with _state_lock:
        _slots.clear()
        _notify_queue.clear()
        _watched_homes.clear()
        _listeners.clear()
