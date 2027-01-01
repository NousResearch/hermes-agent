"""Disk row integrity, ownership and cross-process locking for ``provider_models_cache.json``.

Parallel prefetch workers, SWR refresh threads and other Hermes processes (dashboard, desktop,
CLI) all rewrite the one cache file; each write must re-read it under this lock or a slow writer
puts back the snapshot it loaded before its fetch, dropping rows written meanwhile.
"""

import logging
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional, TypeGuard

from hermes_cli.models_catalog_static import CuratedFallbackModels

logger = logging.getLogger(__name__)

_thread_lock = threading.Lock()
_holder = threading.local()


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


_UNCONDITIONAL = object()


def _may_replace(current: object, observed: object) -> bool:
    """A reply still owns the row it queried. A concurrent offline retry may
    have started a wait on that same row, but cannot supersede a live answer."""
    if observed is _UNCONDITIONAL or current == observed:
        return True
    return (isinstance(current, dict) and isinstance(observed, dict)
            and current.get("recheck") is not None
            and current == {**observed, "retry_at": current.get("retry_at")})


def _replaces_codex_placeholder(current: object, observed: object, entry: Optional[dict]) -> bool:
    """A timed-out picker can save offline hints while its background request is still running."""
    if not entry or entry.get("fallback") or not (fp := entry.get("fp")):
        return False
    if not (_cache_entry_valid(current, fp) and current.get("fallback")):
        return False
    return observed is None or bool(_cache_entry_valid(observed, fp) and observed.get("fallback"))


def _store_cache_entry(cache_key: str, entry: Optional[dict], *, observed: object = _UNCONDITIONAL) -> None:
    """Write one row into the disk cache (``None`` removes it), re-reading it under the thread +
    cross-process locks: a slow fetch worker or another process must never write back the snapshot it
    loaded before fetching."""

    from hermes_cli import models

    def write_row() -> None:
        cache = models._load_provider_models_cache()
        current = cache.get(cache_key)
        if not _may_replace(current, observed) and not (
            cache_key == "openai-codex" and _replaces_codex_placeholder(current, observed, entry)
        ):
            return
        if entry is None:
            cache.pop(cache_key, None)
        else:
            cache[cache_key] = entry
        models._save_provider_models_cache(cache)

    write_under_cache_lock(models._provider_models_cache_path(), write_row)


def refresh_saved_catalogs(provider: Optional[str]) -> None:
    """Mark last known lists for a fresh lookup or invalidate a single provider."""
    from hermes_cli import models

    path = models._provider_models_cache_path()

    # Under the cache lock like every other writer: a locked writer that loaded the cache
    # before this clear would otherwise save its snapshot after it, bringing the row back.
    def clear_file() -> None:
        cache = models._load_provider_models_cache()
        if provider is None:
            if path.exists():
                models._save_provider_models_cache(rows_to_recheck(cache))
            return
        normalized = models._normalized_cache_slug(provider)
        if normalized in cache:
            del cache[normalized]
            models._save_provider_models_cache(cache)

    write_under_cache_lock(path, clear_file)
    openrouter_path = models._openrouter_catalog_disk_path()
    if provider is not None and models._normalized_cache_slug(provider) != "openrouter":
        return

    def refresh_openrouter() -> None:
        if provider is not None:
            openrouter_path.unlink(missing_ok=True)
        elif saved := models._read_json_cache(openrouter_path):
            models._write_json_cache(openrouter_path, {**saved, "manifest_at": None, **new_recheck()})

    write_under_cache_lock(openrouter_path, refresh_openrouter)


def new_recheck() -> dict:
    """The flag an explicit refresh puts on a saved list. Unique, so a check that started before the
    refresh can't pass its failure off as the answer to it."""
    return {"recheck": uuid.uuid4().hex, "retry_at": None}


def rows_to_recheck(cache: dict) -> dict:
    """The rows an explicit refresh keeps: real catalogs, flagged so the next read that may use the
    network asks the provider first. A successful answer replaces the row; if the provider can't be
    reached, its last good list is still there to serve."""
    return {
        key: {**row, **new_recheck()} for key, row in cache.items()
        if isinstance(row, dict) and isinstance(row.get("models"), list) and row["models"] and not row.get("fallback")}


# How long a kept list is served before an unreachable provider is asked again.
_RECHECK_RETRY_SECONDS = 60


def kept_rows(normalized: str, entry: dict, *, force_refresh: bool = False) -> list[str]:
    """A saved row served because no live answer came. Account-gated models stay hidden, which only a
    successful discovery may advertise, unless a refresh kept this row: it showed them before."""
    from hermes_cli import models
    verified = entry.get("recheck") and not entry.get("fallback") and not force_refresh
    return models._chat_catalog_rows([
        m for m in entry["models"] if verified or not models._model_requires_account_discovery(normalized, m)])


def recheck_deferred(row: dict, now: float) -> bool:
    """Whether the provider just failed to answer: serve its kept list without asking again yet."""
    retry_at = row.get("retry_at")
    return isinstance(retry_at, (int, float)) and now < retry_at <= now + _RECHECK_RETRY_SECONDS


def _deferred(row: Any, asked: Any) -> Optional[dict]:
    """*row* with the wait started, or ``None`` when it isn't waiting on the refresh that *asked*, the
    row read before the failed check, belongs to: it was answered or refreshed again meanwhile."""
    if not (isinstance(row, dict) and isinstance(asked, dict) and row.get("recheck")):
        return None
    if row["recheck"] != asked.get("recheck"):
        return None
    return {**row, "retry_at": time.time() + _RECHECK_RETRY_SECONDS}


def defer_recheck(cache_key: str, asked: Any) -> None:
    """Start the wait after a failed recheck. *asked* is the saved row as read before the check."""
    from hermes_cli import models

    def write() -> None:
        cache = models._load_provider_models_cache()
        if row := _deferred(cache.get(cache_key), asked):
            cache[cache_key] = row
            models._save_provider_models_cache(cache)

    write_under_cache_lock(models._provider_models_cache_path(), write)


def defer_openrouter_recheck(asked: Any) -> None:
    """:func:`defer_recheck` for OpenRouter's own saved list."""
    from hermes_cli import models
    path = models._openrouter_catalog_disk_path()

    def write() -> None:
        if row := _deferred(models._read_json_cache(path), asked):
            models._write_json_cache(path, row)

    write_under_cache_lock(path, write)
