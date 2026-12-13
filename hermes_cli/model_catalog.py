"""Remote model catalog fetcher.

``get_catalog()`` returns the parsed manifest: in-process cache (TTL) → disk cache at
``~/.hermes/cache/model_catalog.json`` → master URL fetch. A stale copy is served at once and
revalidated off-thread with ``If-None-Match`` (the URL's ETag is saved inside the cached file);
any fetch failure keeps the stale copy (or ``{}``), and the URL is not retried for
``FETCH_RETRY_DELAY_SECONDS``. ``get_curated_openrouter_models()`` / ``get_curated_nous_models()`` are thin accessors
whose callers fall back to the in-repo lists on ``None``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hermes_cli.version_info import hermes_user_agent
from utils import atomic_json_write

logger = logging.getLogger(__name__)

DEFAULT_CATALOG_URL = (
    "https://hermes-agent.nousresearch.com/docs/api/model-catalog.json")
# The docs site sits behind Vercel, which occasionally 403s non-browser clients (bot
# challenge); the raw GitHub copy is the same manifest and is not bot-gated.
# Order matters: the manifest lives in the docs app's public tree, so its raw
# path is preferred; the legacy website/static path stays second because
# released clients fetch it and a web redirect cannot repair a raw path.
# scripts/build_model_catalog.py keeps the two byte-identical.
DEFAULT_CATALOG_FALLBACK_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/NousResearch/hermes-agent/main/apps/docs/public/api/model-catalog.json",
    "https://raw.githubusercontent.com/NousResearch/hermes-agent/main/website/static/api/model-catalog.json",
)
DEFAULT_TTL_MINUTES = 20
# Legacy key, honoured only when the user set it explicitly; ``ttl_minutes`` is the shipped default.
DEFAULT_TTL_HOURS = DEFAULT_TTL_MINUTES / 60.0
DEFAULT_FETCH_TIMEOUT = 8.0
# After a failed fetch the same URL is not retried in this process for this long: an offline user
# would otherwise wait out the timeout (primary + 2 fallback URLs, ~24 s) on every cold picker build,
# or start another background attempt on every stale open. Same window as the models.dev registry's
# failure backoff.
FETCH_RETRY_DELAY_SECONDS = 300.0
SUPPORTED_SCHEMA_VERSION = 1

# In-process cache, invalidated against the disk file's path + mtime and TTL. The path matters:
# under a multiplexed gateway each profile has its own ``<home>/cache/model_catalog.json``, and
# mtime alone cannot tell two profiles' files apart.
_catalog_cache: dict[str, Any] | None = None
_catalog_cache_source_mtime: float = 0.0
_catalog_cache_source_path: str = ""
# ``monotonic()`` deadline before which a failed fetch is not retried (see FETCH_RETRY_DELAY_SECONDS),
# keyed by (profile home key, "manifest" | "override", URL): one gateway process serves many profiles,
# and a dead override must not skip the manifest's fallback chain when both share a URL. Pickers and
# the background refresh thread touch it concurrently, hence the lock.
_fetch_retry_after: dict[tuple[str, str, str], float] = {}
_fetch_retry_lock = threading.Lock()


def _backoff_key(kind: str, url: str) -> tuple[str, str, str]:
    from hermes_constants import hermes_home_key
    return (hermes_home_key(), kind, url)


def _backing_off(kind: str, url: str) -> bool:
    key = _backoff_key(kind, url)
    with _fetch_retry_lock:
        return time.monotonic() < _fetch_retry_after.get(key, 0.0)


def _note_fetch_result(kind: str, url: str, ok: bool) -> None:
    key = _backoff_key(kind, url)
    with _fetch_retry_lock:
        if ok:
            _fetch_retry_after.pop(key, None)
        else:
            _fetch_retry_after[key] = time.monotonic() + FETCH_RETRY_DELAY_SECONDS


def clear_fetch_backoff() -> None:
    """Forget the active profile's fetch failures so an explicit refresh retries every URL."""
    from hermes_constants import hermes_home_key
    home = hermes_home_key()
    with _fetch_retry_lock:
        for key in [k for k in _fetch_retry_after if k[0] == home]:
            del _fetch_retry_after[key]


def _load_catalog_config() -> dict[str, Any]:
    """Load the ``model_catalog`` config block with defaults filled in."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
    except Exception:
        cfg = {}
    raw = cfg.get("model_catalog")
    if not isinstance(raw, dict):
        raw = {}

    # ``ttl_hours`` (legacy) is honoured only when ``ttl_minutes`` is still at its default —
    # load_config() deep-merges the default in, so "present" alone doesn't mean "user-set".
    ttl_minutes = raw.get("ttl_minutes")
    try:
        ttl_minutes = float(ttl_minutes) if ttl_minutes not in (None, "") else DEFAULT_TTL_MINUTES
    except (TypeError, ValueError):
        ttl_minutes = DEFAULT_TTL_MINUTES
    if ttl_minutes == DEFAULT_TTL_MINUTES and raw.get("ttl_hours"):
        try:
            ttl_minutes = float(raw["ttl_hours"]) * 60.0
        except (TypeError, ValueError):
            pass
    if ttl_minutes <= 0:
        ttl_minutes = DEFAULT_TTL_MINUTES

    return {
        "enabled": bool(raw.get("enabled", True)),
        "url": str(raw.get("url") or DEFAULT_CATALOG_URL),
        "ttl_hours": ttl_minutes / 60.0,
        "providers": raw.get("providers") if isinstance(raw.get("providers"), dict) else {}}


def _cache_path() -> Path:
    """Disk cache path; imported lazily so tests can monkeypatch home."""
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "model_catalog.json"


def manifest_written_at() -> float:
    """mtime of the cached manifest (0 when there is none): lists derived from it record this to
    notice a replaced manifest."""
    try:
        return _cache_path().stat().st_mtime
    except OSError:
        return 0.0


def _confirmed_path() -> Path:
    return _cache_path().with_suffix(".confirmed.json")


@dataclass(frozen=True)
class Changed:
    """A 200: a validated manifest, the ETag that came with it ("" when none) and the URL that served it."""
    body: dict[str, Any]
    etag: str
    url: str


@dataclass(frozen=True)
class Unchanged:
    """A 304: the cached manifest is still the URL's current one."""


@dataclass(frozen=True)
class Failed:
    """A network error, an error status or a manifest that failed validation."""


FetchOutcome = Changed | Unchanged | Failed
UNCHANGED = Unchanged()
FAILED = Failed()

# The manifest file carries the URL and ETag it was served with under this key, so the body and its
# ETag are replaced by one atomic write and can never come from different fetches.
_VALIDATOR_KEY = "_validator"


@dataclass(frozen=True)
class _Validator:
    """The URL that served the cached manifest and that URL's ETag for it."""
    url: str
    etag: str


@dataclass(frozen=True)
class _DiskCopy:
    body: dict[str, Any]
    mtime: float
    validator: _Validator | None


def _parse_validator(raw: Any) -> _Validator | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("url"), str) or not isinstance(raw.get("etag"), str):
        return None
    return _Validator(url=raw["url"], etag=raw["etag"])


def _confirmed_at(validator: _Validator) -> float:
    """When a server last answered 304 for ``validator``, or 0. A 304 renews this record and leaves
    the manifest file untouched, so the file's mtime moves only when its content is replaced (the
    change watcher signs that mtime)."""
    try:
        raw = json.loads(_confirmed_path().read_text(encoding="utf-8-sig"))
        return float(raw["at"]) if _parse_validator(raw) == validator else 0.0
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def _write_confirmed(validator: _Validator) -> None:
    try:
        atomic_json_write(_confirmed_path(), {**asdict(validator), "at": time.time()})
    except OSError as exc:
        logger.info("model catalog confirmation write failed: %s", exc)


def _fetch_manifest(url: str, timeout: float, etag: str = "") -> FetchOutcome:
    """HTTP GET the manifest URL, conditional on ``etag`` when one is given."""
    headers = {"Accept": "application/json", "User-Agent": hermes_user_agent()}
    if etag:
        headers["If-None-Match"] = etag
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
            new_etag = resp.headers.get("ETag") or ""
    except urllib.error.HTTPError as exc:
        # urllib raises on 304 like on any non-2xx status.
        if exc.code == 304 and etag:
            return UNCHANGED
        logger.info("model catalog fetch failed (%s): %s", url, exc)
        return FAILED
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.info("model catalog fetch failed (%s): %s", url, exc)
        return FAILED
    except Exception as exc:  # pragma: no cover — defensive
        logger.info("model catalog fetch errored (%s): %s", url, exc)
        return FAILED
    if not _validate_manifest(data):
        logger.info("model catalog at %s failed schema validation", url)
        return FAILED
    return Changed(body=data, etag=new_etag, url=url)


def _fetch_manifest_with_fallback(
    primary_url: str, timeout: float, fallback_urls: tuple[str, ...] = DEFAULT_CATALOG_FALLBACK_URLS,
    validator: _Validator | None = None,
) -> FetchOutcome:
    """First answer from ``primary_url`` then ``fallback_urls`` (skipping any equal to the primary so a
    raw-GitHub-configured operator doesn't double-fetch) that is not a failure. A 304 ends the chain like
    a 200 does. ``validator``'s ETag is sent only to the URL that issued it: each host has its own."""
    for url in (primary_url, *(u for u in fallback_urls if u and u != primary_url)):
        etag = validator.etag if validator is not None and validator.url == url else ""
        match _fetch_manifest(url, timeout, etag):
            case Failed():
                continue
            case outcome:
                if url != primary_url:
                    logger.info("model catalog primary URL failed; using fallback %s", url)
                return outcome
    return FAILED


def _validate_manifest(data: Any) -> bool:
    """Return True when ``data`` matches the minimum manifest shape."""
    if not isinstance(data, dict):
        return False
    version = data.get("version")
    if not isinstance(version, int) or version > SUPPORTED_SCHEMA_VERSION:
        return False  # future schema we don't understand — refuse rather than guess
    providers = data.get("providers")
    if not isinstance(providers, dict):
        return False
    for pname, pblock in providers.items():
        if not isinstance(pname, str) or not isinstance(pblock, dict):
            return False
        models = pblock.get("models")
        if not isinstance(models, list):
            return False
        if not all(isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip() for m in models):
            return False
    return True


def _read_disk_cache() -> _DiskCopy | None:
    """The cached manifest with its validator, or None when missing or invalid."""
    path = _cache_path()
    try:
        mtime = path.stat().st_mtime
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    validator = _parse_validator(data.pop(_VALIDATOR_KEY, None)) if isinstance(data, dict) else None
    return _DiskCopy(data, mtime, validator) if _validate_manifest(data) else None


def _write_disk_cache(data: dict[str, Any], validator: _Validator | None = None) -> None:
    try:
        atomic_json_write(_cache_path(), {**data, _VALIDATOR_KEY: asdict(validator)} if validator else data)
    except OSError as exc:
        logger.info("model catalog cache write failed: %s", exc)


def _revalidate(url: str, timeout: float, validator: _Validator | None,
                fallback_urls: tuple[str, ...] = DEFAULT_CATALOG_FALLBACK_URLS) -> FetchOutcome:
    """One fetch of the manifest, conditional when ``validator`` (only passed while a servable copy is on
    disk, so a 304 never leaves the caller without data) has an ETag for the URL asked. A 200 replaces the
    cache, a 304 renews its clock, a failure starts the URL's backoff."""
    outcome = _fetch_manifest_with_fallback(url, timeout, fallback_urls, validator)
    match outcome:
        case Changed(body=body, etag=etag, url=source):
            _write_disk_cache(body, _Validator(url=source, etag=etag) if etag else None)
        case Unchanged() if validator is not None:
            _write_confirmed(validator)
    _note_fetch_result("manifest", url, not isinstance(outcome, Failed))
    return outcome


def _is_fresh(ttl_seconds: float, copy: _DiskCopy) -> bool:
    """A server confirmed the cached manifest within the TTL: it was written, or last answered 304, then."""
    now = time.time()
    if now - copy.mtime < ttl_seconds:
        return True
    return copy.validator is not None and now - _confirmed_at(copy.validator) < ttl_seconds


# Stale-while-revalidate: at most one background manifest refresh in flight per cache file (i.e.
# per profile home — profile A's refresh must not suppress profile B's). The refreshed manifest
# lands on disk; the NEXT get_catalog() call picks it up via the mtime check.
_catalog_swr_lock = threading.Lock()
_catalog_swr_inflight: dict[str, threading.Thread] = {}


def _spawn_catalog_swr_refresh(url: str) -> threading.Thread | None:
    """Revalidate the catalog manifest off-thread, deduped per cache path. Returns the refresh thread
    (the one already running, when there is one), or None while the URL is backing off."""
    inflight_key = str(_cache_path())
    with _catalog_swr_lock:
        if (running := _catalog_swr_inflight.get(inflight_key)) is not None:
            return running
        if _backing_off("manifest", url):
            return None

        def _refresh() -> None:
            try:
                copy = _read_disk_cache()
                _revalidate(url, DEFAULT_FETCH_TIMEOUT, copy.validator if copy is not None else None)
            except Exception:
                logger.debug("catalog SWR refresh failed", exc_info=True)
            finally:
                with _catalog_swr_lock:
                    _catalog_swr_inflight.pop(inflight_key, None)

        from agent.memory_provider import spawn_context_thread

        # The picker may be serving a profile scoped by the HERMES_HOME ContextVar (tui_gateway
        # ``_profile_scoped``), so the worker must write THAT profile's cache file.
        thread = spawn_context_thread(_refresh, name="model-catalog-swr")
        _catalog_swr_inflight[inflight_key] = thread
        thread.start()
        return thread


def _remember(data: dict[str, Any], mtime: float) -> dict[str, Any]:
    global _catalog_cache, _catalog_cache_source_mtime, _catalog_cache_source_path
    _catalog_cache, _catalog_cache_source_mtime = data, mtime
    _catalog_cache_source_path = str(_cache_path())
    return data


def _in_process_catalog() -> dict[str, Any] | None:
    """The in-process copy when it mirrors the ACTIVE profile's cache file, else None."""
    if _catalog_cache is not None and _catalog_cache_source_path == str(_cache_path()):
        return _catalog_cache
    return None


def get_catalog(*, force_refresh: bool = False) -> dict[str, Any]:
    """Parsed model catalog manifest, or ``{}`` on failure — never raises, so the CLI works offline
    (callers treat a missing provider/model as "use the in-repo fallback")."""
    cfg = _load_catalog_config()
    if not cfg["enabled"]:
        return {}
    ttl_seconds = max(0.0, cfg["ttl_hours"] * 3600.0)
    copy = _read_disk_cache()

    if not force_refresh and copy is not None:
        disk_fresh = _is_fresh(ttl_seconds, copy)
        cached = _in_process_catalog()
        if disk_fresh and cached is not None and copy.mtime == _catalog_cache_source_mtime:
            return cached
        if not disk_fresh:
            # Stale-while-revalidate: serve the expired disk copy now and revalidate off-thread so the
            # /model picker (which calls this on every open) never blocks on the manifest fetch.
            # Only a cold cache (no disk copy at all) still blocks.
            _spawn_catalog_swr_refresh(cfg["url"])
        return _remember(copy.body, copy.mtime)

    if not force_refresh and copy is None and _backing_off("manifest", cfg["url"]):
        return {}
    outcome = _revalidate(cfg["url"], DEFAULT_FETCH_TIMEOUT, copy.validator if copy is not None else None)
    if (new_copy := _read_disk_cache()) is not None:
        return _remember(new_copy.body, new_copy.mtime)
    if isinstance(outcome, Changed):  # the cache write failed; serve what was fetched
        return _remember(outcome.body, time.time())
    return {}


def revalidate_if_stale(wait: float) -> None:
    """For a picker that cannot update in place: when the cached manifest is stale, give its
    conditional request up to ``wait`` seconds before the picker draws. A slower answer still lands on
    disk for the next open. A cold or fresh cache is left to :func:`get_catalog`."""
    cfg = _load_catalog_config()
    if not cfg["enabled"]:
        return
    copy = _read_disk_cache()
    if copy is None or _is_fresh(max(0.0, cfg["ttl_hours"] * 3600.0), copy):
        return
    if (refresh := _spawn_catalog_swr_refresh(cfg["url"])) is not None:
        refresh.join(wait)


def refresh_interval_seconds() -> float:
    """Return the configured catalog TTL in seconds (also the OpenRouter curated list's disk TTL)."""
    return max(60.0, _load_catalog_config()["ttl_hours"] * 3600.0)


def refresh_catalogs() -> bool:
    """The explicit refresh behind ``/model --refresh``, ``hermes model --refresh`` and ``model.options
    {refresh: true}``: drop every cached provider list and fetch backoff, then revalidate the manifest
    now (a 304 still counts as fresh). Blocking."""
    from hermes_cli.models import clear_provider_models_cache
    clear_provider_models_cache()
    return bool(get_catalog(force_refresh=True))


def _fetch_provider_override(provider: str) -> dict[str, Any] | None:
    """If ``model_catalog.providers.<name>.url`` is set, fetch that instead."""
    cfg = _load_catalog_config()
    if not cfg["enabled"]:
        return None
    provider_cfg = cfg["providers"].get(provider)
    if not isinstance(provider_cfg, dict):
        return None
    override_url = provider_cfg.get("url")
    if not isinstance(override_url, str) or not override_url.strip():
        return None
    # Overrides are usually third-party self-hosted: skip the disk cache, re-request every call
    # (except during a failure backoff; the caller then falls back to the main manifest).
    override_url = override_url.strip()
    if _backing_off("override", override_url):
        return None
    outcome = _fetch_manifest(override_url, DEFAULT_FETCH_TIMEOUT)
    _note_fetch_result("override", override_url, isinstance(outcome, Changed))
    return outcome.body if isinstance(outcome, Changed) else None


def _block_of(manifest: dict[str, Any] | None, provider: str) -> dict[str, Any] | None:
    block = (manifest or {}).get("providers", {}).get(provider)
    return block if isinstance(block, dict) else None


def _get_provider_block(provider: str) -> dict[str, Any] | None:
    """Return the provider's manifest block, respecting per-provider overrides."""
    return _block_of(_fetch_provider_override(provider), provider) or _block_of(get_catalog(), provider)


def _block_ids(block: dict[str, Any] | None) -> list[tuple[str, dict[str, Any]]]:
    """``(id, entry)`` for every model entry of ``block`` with a non-empty id."""
    models = (block or {}).get("models", [])
    return [(mid, m) for m in models if isinstance(m, dict) and (mid := str(m.get("id") or "").strip())]


def get_curated_openrouter_models() -> list[tuple[str, str]] | None:
    """OpenRouter's curated ``[(id, description), ...]`` from the manifest."""
    rows = _block_ids(_get_provider_block("openrouter"))
    return [(mid, str(m.get("description") or "")) for mid, m in rows] or None


def get_curated_nous_models() -> list[str] | None:
    """Nous Portal's curated model ids from the manifest."""
    return [mid for mid, _ in _block_ids(_get_provider_block("nous"))] or None


def _default_model_from_block(block: dict[str, Any] | None) -> str | None:
    """Id of the model entry labeled ``"default": true``, or None."""
    return next((mid for mid, m in _block_ids(block) if m.get("default")), None)


def get_default_model_from_cache(provider: str) -> str | None:
    """The manifest's labeled default for ``provider`` (the model Hermes silently lands on when the
    user never picked one) — in-process then disk cache only, never a fetch."""
    cached = _in_process_catalog()
    found = _default_model_from_block(_block_of(cached, provider)) if cached is not None else None
    if found:
        return found
    copy = _read_disk_cache()
    return _default_model_from_block(_block_of(copy.body, provider)) if copy is not None else None


def seed_cache_from_checkout(project_root: Path | str) -> bool:
    """Overwrite the disk cache with the checkout's model-catalog manifest.

    After ``hermes update`` that file IS the newest catalog, so the picker stays current even
    when the remote fetch is bot-gated. The docs app's copy at
    ``apps/docs/public/api/model-catalog.json`` is preferred; the legacy copy at
    ``website/static/api/model-catalog.json`` (kept for the raw URL released clients fetch)
    still seeds pre-relocation checkouts. Validated, then written via the same atomic writer."""
    for rel in (
        ("apps", "docs", "public", "api", "model-catalog.json"),
        ("website", "static", "api", "model-catalog.json"),
    ):
        src = Path(project_root).joinpath(*rel)
        try:
            with open(src, encoding="utf-8-sig") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("model catalog seed from checkout skipped (%s): %s", src, exc)
            continue
        if not _validate_manifest(data):
            logger.debug("model catalog seed from checkout skipped: invalid manifest at %s", src)
            continue
        _write_disk_cache(data)
        reset_cache()  # drop the in-process copy so the next read picks up the seed
        return True
    return False


def reset_cache() -> None:
    """Clear the in-process cache and fetch-failure backoff. Used by tests and ``hermes model --refresh``."""
    global _catalog_cache, _catalog_cache_source_mtime, _catalog_cache_source_path
    with _fetch_retry_lock:
        _fetch_retry_after.clear()
    _catalog_cache = None
    _catalog_cache_source_mtime = 0.0
    _catalog_cache_source_path = ""
