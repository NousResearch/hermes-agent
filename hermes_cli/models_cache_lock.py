"""Disk row integrity, ownership, refresh coordination and locking for ``provider_models_cache.json``.

Parallel prefetch workers, SWR refresh threads and other Hermes processes (dashboard, desktop,
CLI) all rewrite the one cache file; each write must re-read it under this lock or a slow writer
puts back the snapshot it loaded before its fetch, dropping rows written meanwhile.
"""

import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional, TypeGuard

from agent.memory_provider import spawn_context_thread
from hermes_cli.models_catalog_static import CuratedFallbackModels

logger = logging.getLogger(__name__)

_thread_lock = threading.Lock()
_holder = threading.local()
_swr_refresh_lock = threading.Lock()
_swr_refresh_inflight: dict[str | tuple[str, str], threading.Event] = {}


def _swr_refresh_key(cache_key: str) -> str | tuple[str, str]:
    # Each routed profile has its own disk cache and credentials.
    from hermes_constants import get_hermes_home_override, hermes_home_key
    return cache_key if get_hermes_home_override() is None else (hermes_home_key(), cache_key)


def wait_for_provider_models_refresh(cache_key: str, *, timeout: float) -> bool:
    """Wait for this profile's in-flight catalog refresh, if any. Call off the event loop."""
    key = _swr_refresh_key(cache_key)
    with _swr_refresh_lock:
        done = _swr_refresh_inflight.get(key)
    return done is None or done.wait(timeout)


def start_background_cache_refresh(cache_key: str, refresh: Callable[[], None]) -> None:
    """Run one refresh per profile and key, carrying its scope into the worker."""
    key = _swr_refresh_key(cache_key)
    with _swr_refresh_lock:
        if key in _swr_refresh_inflight:
            return
        done = _swr_refresh_inflight[key] = threading.Event()

    def run() -> None:
        try:
            refresh()
        finally:
            with _swr_refresh_lock:
                _swr_refresh_inflight.pop(key, None)
                done.set()

    spawn_context_thread(run, name=f"model-cache-swr-{cache_key}").start()


@contextmanager
def provider_models_cache_lock(path: Path):
    from hermes_cli.auth import _file_lock
    with _thread_lock, _file_lock(path.with_name(path.name + ".lock"), _holder, 10.0,
                                  f"Timed out waiting for the provider models cache lock ({path})"):
        yield


def write_under_cache_lock(path: Path, write: Callable[[], None]) -> None:
    """Run ``write`` (re-read, set one row, save) under the thread + cross-process lock.

    The file is a cache: an unwritable home or a wedged lock skips the write instead of failing
    the model listing that triggered it."""
    try:
        with provider_models_cache_lock(path):
            write()
    except (OSError, TimeoutError):
        logger.debug("provider models cache write skipped (%s)", path, exc_info=True)


def _cache_entry_valid(
    entry: Any, fp: str, *, allow_empty: bool = False) -> TypeGuard[dict[str, Any]]:
    """Well-formed cache row for fingerprint *fp*. Requires a numeric ``at`` so corrupt disk state
    degrades to a cache miss instead of raising; empty model lists are valid only when the caller
    opts into an authoritative empty catalog."""
    return (
        isinstance(entry, dict)
        and entry.get("fp") == fp
        and isinstance(entry.get("models"), list)
        and (allow_empty or bool(entry["models"]))
        and isinstance(entry.get("at"), (int, float))
        and not isinstance(entry.get("at"), bool))


def _cache_entry(fp: str, models: list[str], at: Optional[float] = None) -> dict:
    """One provider row of the disk cache: credential fingerprint, write time, model ids."""
    return {"fp": fp, "at": time.time() if at is None else at, "models": list(models)}


def _live_result_entry(
    fp: str, live: list[str], existing: Any, at: Optional[float] = None, *, route: str = "") -> Optional[dict]:
    """Row to store for a ``provider_model_ids`` result, or ``None`` to keep *existing*: a curated
    fallback never replaces the account's real catalog for the same credentials, and when it is
    stored it is flagged so it expires on the short fallback TTL. *route* names the account and
    endpoint that answered."""
    if not isinstance(live, CuratedFallbackModels):
        return {**_cache_entry(fp, live, at), **({"route": route} if route else {})}
    if _cache_entry_valid(existing, fp) and not existing.get("fallback"):
        return None
    return {**_cache_entry(fp, live, at), "fallback": True}


def _catalog_route(api_key: str, base_url: str) -> str:
    """One account on one endpoint, or "" when either is unknown. Unlike the credential fingerprint it
    ignores ``auth.json``, which every routed switch rewrites (pool counters, rotated tokens)."""
    from hermes_cli.models import _custom_endpoint_fingerprint

    url = base_url.strip().rstrip("/").lower()
    return f"{url}#{_custom_endpoint_fingerprint(api_key, None, None)}" if api_key and url else ""


def discovery_route(provider: str) -> str:
    """The route ``provider_model_ids`` lists *provider* with; "" for a login or a configured relay, and
    for a provider with a fetcher of its own, which may pick another key (Anthropic's reads ``model.api_key``)."""
    from hermes_cli import models as _m

    if provider in _m._RELAY_AWARE_CATALOG_FETCHERS:
        return _catalog_route(_m._provider_env("OPENAI_API_KEY"), _m._openai_discovery_base_url(provider))
    if _m._catalog_fetcher(provider) or _m._configured_relay_base_url(provider, respect_opt_in=False):
        return ""
    return _catalog_route(*_m._api_key_credentials(provider))


def saved_catalog_lists(provider: str, model: str, api_key: str, base_url: Optional[str]) -> bool:
    """Whether the list saved for this account and endpoint, at any age, names *model*. Never fetches."""
    from hermes_cli import models as _m
    from providers import get_provider_profile

    entry = _m._load_provider_models_cache().get(provider)
    if not isinstance(entry, dict) or not _cache_entry_valid(entry, entry.get("fp") or ""):
        return False
    if entry.get("fallback") or model not in entry["models"]:
        return False
    if route := entry.get("route"):
        return route == _catalog_route(api_key, base_url or "")
    # These logins have a fingerprint of their own that a token refresh does not change.
    login = provider == "openai-codex" or getattr(get_provider_profile(provider), "auth_type", "") == "external_process"
    return login and entry.get("fp") == _m._credential_fingerprint(provider)
