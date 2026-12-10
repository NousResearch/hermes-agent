"""Per-model reasoning capabilities from OpenRouter-schema ``/v1/models`` catalogs.

Split out of ``hermes_cli.models``. OpenRouter and
Nous Portal share one implementation parametrized by :class:`_CapsSource`; the per-source module
globals (``_openrouter_reasoning_caps_cache``, ``_nous_caps_disk_checked``, ...) stay defined on
``hermes_cli.models`` — tests reset them there — and are read/written by attribute name.

Tri-state contract for callers deciding whether to emit reasoning controls: a dict with
``supports_reasoning: True`` (+ ``supported_efforts``, ``mandatory``) — the route advertises
reasoning controls; ``supports_reasoning: False`` — the catalog knows the model and it does NOT
accept them (definitive negative); ``None`` — unknown (catalog not loaded, model not listed,
malformed).
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


logger = logging.getLogger("hermes_cli.models")

Caps = dict[str, Optional[dict[str, Any]]]


def _origin():
    from hermes_cli import models
    return models


def parse_openrouter_reasoning_capabilities(item: Any) -> Optional[dict[str, Any]]:
    """Normalize one OpenRouter catalog entry's reasoning metadata.

    ``supported_parameters`` contains ``"reasoning"`` when the route accepts reasoning controls at
    all; a top-level ``reasoning`` object may add ``mandatory`` / ``supported_efforts``. A missing
    or malformed ``supported_parameters`` is "unknown" (None), like ``_openrouter_model_supports_tools``.
    """
    if not isinstance(item, dict):
        return None
    params = item.get("supported_parameters")
    if not isinstance(params, list):
        return None
    if "reasoning" not in params:
        return {"supports_reasoning": False}
    reasoning = item.get("reasoning")
    if not isinstance(reasoning, dict):
        reasoning = {}
    raw_efforts = reasoning.get("supported_efforts")
    efforts: Optional[list[str]] = None
    if isinstance(raw_efforts, list):
        efforts = list(dict.fromkeys(str(e).strip().lower() for e in raw_efforts if str(e).strip()))
    return {"supports_reasoning": True, "supported_efforts": efforts, "mandatory": reasoning.get("mandatory") is True}


def _catalog_item_supports_vision(item: Any) -> Optional[bool]:
    """Image input per one catalog entry's ``architecture.input_modalities``; None when the entry
    does not say (absent or malformed), so the caller keeps looking instead of reading text-only."""
    arch = item.get("architecture") if isinstance(item, dict) else None
    mods = arch.get("input_modalities") if isinstance(arch, dict) else None
    return "image" in mods if isinstance(mods, list) else None


# ── Disk mirror ────────────────────────────────────────────────────────
#
# In-process caches are always cold in a short-lived process, and every consumer is on a hot path
# that must never block on HTTP — so without a disk copy, `hermes -p`, a cron job, or a freshly
# booted gateway answers "capability unknown" for its whole first turn. One file holds every
# catalog keyed by URL: OpenRouter and the Portal list different models, and a staging Portal must
# not answer for production.
_REASONING_CAPS_DISK_TTL_SECONDS = 24 * 3600


def _reasoning_caps_disk_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "reasoning_caps.json"


def _read_reasoning_caps_disk() -> dict[str, Any]:
    from hermes_cli.models import _read_json_cache
    return _read_json_cache(_reasoning_caps_disk_path()) or {}


def _load_reasoning_caps_disk(url: str) -> tuple[Optional[Caps], float]:
    """Return ``(caps, age_seconds)`` for *url*, or ``(None, 0.0)``."""
    entry = _read_reasoning_caps_disk().get(url)
    caps = entry.get("caps") if isinstance(entry, dict) else None
    if not isinstance(caps, dict) or not caps:
        return None, 0.0
    try:
        age = max(0.0, time.time() - float(entry.get("ts") or 0))
    except (TypeError, ValueError):
        age = float(_REASONING_CAPS_DISK_TTL_SECONDS)
    return {str(mid): model_caps for mid, model_caps in caps.items()}, age


def _save_reasoning_caps_disk(url: str, caps: Caps) -> None:
    """Merge *url*'s catalog into the shared disk mirror, atomically."""
    from hermes_cli.models import _write_json_cache
    try:
        data = _read_reasoning_caps_disk()
        data[url] = {"ts": time.time(), "caps": caps}
        _write_json_cache(_reasoning_caps_disk_path(), data, indent=0, separators=(",", ":"))
    except Exception as exc:
        logger.debug("Failed to save reasoning-caps disk cache: %s", exc)


def _warm_reasoning_caps_async(refresh) -> None:
    """Run *refresh* in a daemon thread (fire-and-forget) so a cold/stale cache is warm for the
    next call or, via the disk mirror, the next process without this turn blocking on HTTP.
    Callers own the once-per-process guard; the fetch keeps its own failure TTL."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    # copy_context: the Portal URL and disk mirror are the calling profile's, not the launch home's.
    threading.Thread(target=contextvars.copy_context().run, args=(refresh,), name="reasoning-caps-warm", daemon=True).start()


def _hydrate_reasoning_caps_from_disk(url: str, refresh) -> Optional[Caps]:
    """The disk copy of *url*'s catalog, queueing *refresh* when it's stale. A copy past its TTL is
    still returned — a stale verdict beats no verdict, and capabilities change rarely."""
    caps, age = _load_reasoning_caps_disk(url)
    if caps is not None and age >= _REASONING_CAPS_DISK_TTL_SECONDS:
        _warm_reasoning_caps_async(refresh)
    return caps


def _seed_reasoning_caps(url: str, items: Any) -> Optional[Caps]:
    """Parse a ``/v1/models`` ``data`` array and mirror it for *url*.

    Takes the payload rather than fetching it, so picker and pricing fetches (same document) leave
    the mirror warm at no network cost. None when the array has no usable entries — callers
    remember that as a failure rather than caching empty.
    """
    if not isinstance(items, list):
        return None
    caps_by_id: Caps = {}
    for item in items:
        mid = str(item.get("id") or "").strip() if isinstance(item, dict) else ""
        if mid:
            caps = parse_openrouter_reasoning_capabilities(item)
            vision = _catalog_item_supports_vision(item)
            if vision is not None:
                # Independent of the reasoning verdict: an entry may state one and not the other.
                caps = {**(caps or {}), "supports_vision": vision}
            caps_by_id[mid] = caps
    if not caps_by_id:
        return None
    _save_reasoning_caps_disk(url, caps_by_id)
    return caps_by_id


def _fetch_reasoning_caps_catalog(url: str, timeout: float) -> Optional[Caps]:
    """Fetch one OpenRouter-shaped ``/v1/models`` catalog → per-model caps; None when unreachable or
    empty so callers remember the failure. Sends a User-Agent: the Portal 403s anonymous reads."""
    from hermes_cli.version_info import hermes_user_agent
    m = _origin()
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": hermes_user_agent()})
        with m._urlopen_model_catalog_request(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode())
    except Exception:
        return None
    return _seed_reasoning_caps(url, payload.get("data"))


# ── Per-source cache (OpenRouter, Nous Portal) ─────────────────────────

@dataclass(frozen=True)
class _CapsSource:
    """One catalog's cache slots on ``hermes_cli.models`` plus how to name its URL.

    ``cache``: model id → parsed caps from one full-catalog fetch, kept for the process lifetime.
    ``failed_at``: monotonic timestamp of the last FAILED fetch; suppresses re-fetch storms from
    per-turn callers for 60s (mirrors the LM Studio/Ollama probe caching). ``disk_checked`` /
    ``warm_started``: once-per-process guards for the disk hydrate and the background warm.
    ``vision_refreshed``: once-per-process guard for the vision lookup's own catalog read.
    """
    cache: str
    failed_at: str
    disk_checked: str
    warm_started: str
    url: Callable[[], str]
    vision_refreshed: str = ""
    # True when the URL (hence the catalog) follows the active profile's credentials/.env: under a
    # routed profile the slots then live per home, and the once-per-process guards must not let the
    # launch profile's disk hydrate or warm count as another profile's.
    per_profile: bool = False

    def get(self, slot: str):
        if not self.per_profile:
            return getattr(_origin(), getattr(self, slot))
        from hermes_cli.models_profile_cache import profile_slot_get
        return profile_slot_get(_origin(), getattr(self, slot), False if slot in ("disk_checked", "warm_started") else None)

    def set(self, slot: str, value) -> None:
        if not self.per_profile:
            setattr(_origin(), getattr(self, slot), value)
            return
        from hermes_cli.models_profile_cache import profile_slot_set
        profile_slot_set(_origin(), getattr(self, slot), value)


def _fetch_caps(src: _CapsSource, timeout: float = 6.0, *, force: bool = False) -> Optional[Caps]:
    """Fetch + cache the source's per-model caps. None (without poisoning the cache) when
    unreachable, so callers retry later and fall back meanwhile."""
    cached = src.get("cache")
    if cached is not None and not force:
        return cached
    failed_at = src.get("failed_at")
    if failed_at is not None and (time.monotonic() - failed_at) < 60:
        return None
    caps_by_id = _fetch_reasoning_caps_catalog(src.url(), timeout)
    if caps_by_id is None:
        src.set("failed_at", time.monotonic())
        return None
    src.set("cache", caps_by_id)
    return caps_by_id


def _caps_cached(src: _CapsSource) -> Optional[Caps]:
    """Cache-only caps: memory, else the disk mirror. Never HTTP.

    One disk attempt per process: for the Portal, naming the catalog means resolving credentials,
    which can itself reach the network to refresh a token — too expensive for a per-turn caller.
    """
    if src.get("cache") is None and not src.get("disk_checked"):
        src.set("disk_checked", True)
        src.set("cache", _hydrate_reasoning_caps_from_disk(src.url(), lambda: _fetch_caps(src, force=True)))
    return src.get("cache")


def _model_caps(src: _CapsSource, model_id: Optional[str], *, timeout: float, allow_fetch: bool) -> Optional[dict[str, Any]]:
    model = str(model_id or "").strip()
    if not model:
        return None
    caps_by_id = _caps_cached(src)
    if caps_by_id is None and allow_fetch:
        caps_by_id = _fetch_caps(src, timeout=timeout)
    caps = caps_by_id.get(model) if caps_by_id is not None else None
    # An entry that states only its modalities carries no reasoning verdict: still "unknown".
    return caps if isinstance(caps, dict) and "supports_reasoning" in caps else None


def _warm_caps_async(src: _CapsSource) -> None:
    if src.get("warm_started") or _caps_cached(src) is not None:
        return
    src.set("warm_started", True)
    _warm_reasoning_caps_async(lambda: _fetch_caps(src, force=True))


def refresh_reasoning_caps_async(provider: Optional[str]) -> None:
    """Force a background re-fetch of *provider*'s reasoning-capability catalog.

    The in-memory cache is otherwise held for the process lifetime, so a route that flips to
    reasoning-mandatory mid-process (GLM-5.3-flash, Sep 2026) keeps being sent disables it now
    rejects. Called from the conversation loop's reasoning_mandatory recovery so the profile guard
    is right again on the next request; no-op for providers without a catalog.
    """
    src = {"nous": _NOUS_CAPS, "nous-portal": _NOUS_CAPS, "nousresearch": _NOUS_CAPS,
           "openrouter": _OPENROUTER_CAPS}.get(str(provider or "").strip().lower())
    if src is not None:
        _warm_reasoning_caps_async(lambda: _fetch_caps(src, force=True))


_OPENROUTER_CATALOG_URL = "https://openrouter.ai/api/v1/models"

_OPENROUTER_CAPS = _CapsSource(
    "_openrouter_reasoning_caps_cache", "_openrouter_reasoning_caps_failed_at",
    "_openrouter_caps_disk_checked", "_openrouter_caps_warm_started",
    lambda: _OPENROUTER_CATALOG_URL,
)
# Nous Portal serves OpenRouter's catalog schema, so the same parser and contract apply. Its own
# cache because the two catalogs list different models (and different capabilities for shared ids).
_NOUS_CAPS = _CapsSource(
    "_nous_reasoning_caps_cache", "_nous_reasoning_caps_failed_at",
    "_nous_caps_disk_checked", "_nous_caps_warm_started",
    lambda: nous_catalog_url(), vision_refreshed="_nous_caps_vision_refreshed", per_profile=True,
)


def nous_catalog_url() -> str:
    """The Portal ``/v1/models`` URL for the endpoint we actually talk to (``NOUS_INFERENCE_BASE_URL``
    → resolved credential base → prod), so a staging profile reads staging's capabilities."""
    from hermes_cli.models_pricing import _resolve_nous_pricing_credentials
    return f"{_resolve_nous_pricing_credentials()[1]}/v1/models"


# Live-catalog metadata first (ported from PrimeIntellect-ai/prime-agent#1258): OpenRouter's /v1/models
# entries advertise reasoning support via supported_parameters + a reasoning object, which covers every
# routed vendor without a hand-maintained prefix list. The static prefix allowlist repeatedly went
# stale one vendor at a time (nvidia/ missing → #75386; same class as tencent/, xiaomi/ additions before
# it) — metadata makes new vendors work without a code change. One catalog fetch per process, cached;
# unknown (catalog unreachable / unlisted model) falls back to the static list.
def openrouter_model_reasoning_capabilities(
    model_id: Optional[str], *, timeout: float = 6.0, allow_fetch: bool = False,
) -> Optional[dict[str, Any]]:
    """Live-catalog reasoning capabilities for an OpenRouter model (tri-state, see module doc).
    CACHE-ONLY by default — safe on per-request hot paths (never blocks on HTTP)."""
    return _model_caps(_OPENROUTER_CAPS, model_id, timeout=timeout, allow_fetch=allow_fetch)


# ── Flex tier endpoints (``service_tier: "flex"``) ─────────────────────
#
# OpenRouter lists each tier as its own endpoint of a model; ``/api/v1/models/<id>/endpoints`` carries
# ``endpoints[].service_tier`` (``"flex"`` / ``"priority"`` / null). Per-model, so a separate small
# disk mirror from the full-catalog caps above. Tri-state like the caps: None = unknown (unreachable).
_FLEX_DISK_TTL_SECONDS = 24 * 3600
_FLEX_FAILURE_TTL_SECONDS = 60
_flex_memo: dict[str, bool] = {}
_flex_failed_at: dict[str, float] = {}
_flex_unknown_logged: set[str] = set()


def openrouter_flex_overrides(model_id: Optional[str], provider: Optional[str], base_url: Optional[str], normalize_provider) -> Optional[dict[str, str]]:
    """``service_tier: "flex"`` for an explicit OpenRouter route only; None elsewhere (first-party
    OpenAI flex is not wired). A model OpenRouter lists no flex endpoint for is not sent it; when
    the endpoints document is unreachable flex is sent anyway (OpenRouter routes at standard price
    if the model has none) and that is logged once per model."""
    host = (urllib.parse.urlparse(str(base_url or "")).hostname or "").lower()
    if not provider or normalize_provider(provider) != "openrouter" or host not in ("", "openrouter.ai"):
        return None
    has_flex = openrouter_model_has_flex(model_id)
    if has_flex is False:
        return None
    if has_flex is None and model_id not in _flex_unknown_logged:
        _flex_unknown_logged.add(str(model_id))
        logger.info("OpenRouter flex endpoints for %s unknown (offline?); sending service_tier=flex anyway", model_id)
    return {"service_tier": "flex"}


def _flex_disk_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "openrouter_flex_endpoints.json"


def openrouter_model_has_flex(model_id: Optional[str], *, timeout: float = 4.0) -> Optional[bool]:
    """Whether OpenRouter lists a flex endpoint for *model_id* (a ``:variant`` suffix is ignored).

    Memory, then the 24h disk mirror, then one GET of the public endpoints document (no key). None
    when it cannot be told (unreachable, malformed); failures are not retried for 60s."""
    model = str(model_id or "").strip().split(":")[0]
    if not model:
        return None
    if model in _flex_memo:
        return _flex_memo[model]
    m = _origin()
    entry = (m._read_json_cache(_flex_disk_path()) or {}).get(model)
    if isinstance(entry, dict) and isinstance(entry.get("flex"), bool):
        try:
            fresh = time.time() - float(entry.get("ts") or 0) < _FLEX_DISK_TTL_SECONDS
        except (TypeError, ValueError):
            fresh = False
        if fresh:
            _flex_memo[model] = entry["flex"]
            return entry["flex"]
    failed_at = _flex_failed_at.get(model)
    if failed_at is not None and time.monotonic() - failed_at < _FLEX_FAILURE_TTL_SECONDS:
        return None
    try:
        from hermes_cli.version_info import hermes_user_agent
        url = f"{_OPENROUTER_CATALOG_URL}/{urllib.parse.quote(model, safe='/')}/endpoints"
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": hermes_user_agent()})
        with m._urlopen_model_catalog_request(req, timeout=timeout) as resp:
            endpoints = json.loads(resp.read().decode())["data"]["endpoints"]
        if not isinstance(endpoints, list):
            raise ValueError("endpoints is not a list")
        flex = any(isinstance(e, dict) and e.get("service_tier") == "flex" for e in endpoints)
    except Exception as exc:
        logger.debug("OpenRouter endpoints lookup for %s failed: %s", model, exc, exc_info=True)
        _flex_failed_at[model] = time.monotonic()
        return None
    _flex_memo[model] = flex
    try:
        data = m._read_json_cache(_flex_disk_path()) or {}
        data[model] = {"ts": time.time(), "flex": flex}
        m._write_json_cache(_flex_disk_path(), data, indent=0, separators=(",", ":"))
    except Exception as exc:
        logger.debug("Failed to save flex-endpoints disk cache: %s", exc, exc_info=True)
    return flex


def nous_model_reasoning_capabilities(
    model_id: Optional[str], *, timeout: float = 6.0, allow_fetch: bool = False,
) -> Optional[dict[str, Any]]:
    """Nous Portal counterpart of :func:`openrouter_model_reasoning_capabilities`; warm the cache
    with :func:`warm_nous_reasoning_caps_async` from hot paths."""
    return _model_caps(_NOUS_CAPS, model_id, timeout=timeout, allow_fetch=allow_fetch)


def nous_model_supports_vision(
    model_id: Optional[str], *, timeout: float = 6.0, allow_fetch: bool = False,
) -> Optional[bool]:
    """Whether the Portal serves *model_id* with image input, from the same ``/v1/models`` catalog
    (tri-state: None = the catalog is unavailable or does not list the model's modalities).

    The Portal is the authority for what its own route accepts: models.dev has no Nous catalog, and
    a vendor's catalog can lack the exact id the Portal serves. A mirror written before modalities
    were recorded holds no verdict for any model, so with *allow_fetch* it is refetched rather than
    answering "unknown" until its TTL, or for the life of a long-running process. One successful
    read per process settles it: a catalog that really lists no modalities is not asked again, and
    images that arrive together wait for that one read instead of each starting their own.
    """
    model = str(model_id or "").strip()
    if not model:
        return None
    src = _NOUS_CAPS
    _drop_caps_from_other_endpoint(src)
    if allow_fetch and not src.get("vision_refreshed"):
        caps_by_id = src.get("cache")
        if caps_by_id is None or not _records_vision(caps_by_id):
            with _vision_read_lock():
                caps_by_id = _caps_cached(src)
                if _needs_vision_read(src, caps_by_id):
                    fresh = _fetch_caps(src, timeout=timeout, force=caps_by_id is not None)
                    if fresh is not None:
                        src.set("vision_refreshed", True)
                        caps_by_id = fresh
    else:
        caps_by_id = _caps_cached(src)
    entry = caps_by_id.get(model) if caps_by_id is not None else None
    verdict = entry.get("supports_vision") if isinstance(entry, dict) else None
    return verdict if isinstance(verdict, bool) else None


_VISION_READ_LOCKS: dict[str, threading.Lock] = {}
_VISION_READ_LOCKS_GUARD = threading.Lock()


def _vision_read_lock() -> threading.Lock:
    """One lock per profile home: the catalog slots are per profile, so a slow Portal read for one
    profile must not hold up another profile's first image."""
    from hermes_constants import hermes_home_key

    key = hermes_home_key()
    with _VISION_READ_LOCKS_GUARD:
        return _VISION_READ_LOCKS.setdefault(key, threading.Lock())


def _drop_caps_from_other_endpoint(src: _CapsSource) -> None:
    """Forget the cached catalog once the profile's Portal URL changes (re-login to staging,
    ``NOUS_INFERENCE_BASE_URL`` edited under a running gateway): the cache slots are per profile,
    not per URL, and the old endpoint's modalities must not decide what the new one is sent."""
    from hermes_constants import hermes_home_key

    url, home = src.url(), hermes_home_key()
    previous = _CATALOG_URL_BY_HOME.setdefault(home, url)
    if previous == url:
        return
    for slot in ("cache", "failed_at"):
        src.set(slot, None)
    for slot in ("disk_checked", "vision_refreshed"):
        src.set(slot, False)
    _CATALOG_URL_BY_HOME[home] = url


# Profile home -> the Portal URL its Nous catalog slots were last read for.
_CATALOG_URL_BY_HOME: dict[str, str] = {}


def _needs_vision_read(src: _CapsSource, caps_by_id: Optional[Caps]) -> bool:
    return not src.get("vision_refreshed") and (caps_by_id is None or not _records_vision(caps_by_id))


def _records_vision(caps_by_id: Caps) -> bool:
    return any(isinstance(caps, dict) and "supports_vision" in caps for caps in caps_by_id.values())


def warm_openrouter_reasoning_caps_async() -> None:
    """Warm the OpenRouter reasoning-capability cache in the background."""
    _warm_caps_async(_OPENROUTER_CAPS)


def warm_nous_reasoning_caps_async() -> None:
    """Nous Portal counterpart of :func:`warm_openrouter_reasoning_caps_async`."""
    _warm_caps_async(_NOUS_CAPS)
