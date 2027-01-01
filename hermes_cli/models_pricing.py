"""Live model pricing.

OpenRouter-compatible ``/v1/models`` pricing fetch with a per-endpoint/per-credential cache,
Nous Portal sale chrome and org-policy filtering, and the Vercel AI Gateway / Novita / Fireworks /
DeepInfra pricing adapters. Split out of ``hermes_cli.models``; helpers still defined there are
looked up on ``hermes_cli.models`` at call time so ``patch("hermes_cli.models.<name>")`` mocks keep
intercepting.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
import urllib.request
from typing import Any, Optional
from hermes_cli.models_reasoning_caps import _seed_reasoning_caps


# Cache: maps model_id → {"prompt": str, "completion": str} per endpoint
_pricing_cache: dict[str, dict[str, dict[str, str]]] = {}
# (profile key, provider) → endpoint cache key last fetched, so cached_only reads find the right entry.
_pricing_provider_cache_keys: dict[tuple[str, str], str] = {}

# A failed fetch caches its empty result too, so an unreachable endpoint isn't re-dialed on every
# call — but only until this deadline. Cached forever, one blip at startup would mean no live model
# discovery for the life of a process that runs for weeks (gateway, desktop backend), silently:
# every caller falls back to a curated list meanwhile.
_FAILED_CATALOG_TTL_SECONDS = 120.0

# A persisted catalog is a restart hand-off, not a second source of truth. In memory a catalog
# without a policy TTL lives for the process lifetime; on disk that would mean forever, since
# the picker's refresh path does not force a re-fetch while an entry is resident. Bound the
# snapshot: once past it, a restart loads nothing and the next fetch (prewarm or refresh)
# writes a fresh one. A refresh inside the window replaces the snapshot in place.
_DISK_CATALOG_TTL_SECONDS = 24 * 60 * 60.0

_pricing_cache_retry_after: dict[str, float] = {}
# Guards a catalog and its deadline as one unit: expiring one key (reader or sweep) pops two tables, and a
# refresh landing between the pops would otherwise keep its catalog without its deadline, forever.
_pricing_cache_lock = threading.Lock()

# (home path, cache key) pairs whose disk file this process already read once. Keyed on the home because the
# backend multiplexes profiles: get_hermes_home() is context-local, and a miss for one profile must not
# suppress another profile's lookup of the same key.
_disk_cache_checked: set[tuple[str, str]] = set()
_PRICING_DISK_CACHE_NAME = "pricing-cache.json"
# The prewarm daemon thread and a foreground fetch can both persist a catalog; the
# save is a read-modify-write of one JSON file, so without a lock the loser's
# read drops the winner's entry from disk (last-writer-wins).
_disk_cache_lock = threading.Lock()


def _disk_cache_path() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _PRICING_DISK_CACHE_NAME


def _load_disk_catalog(cache_key: str) -> tuple[dict[str, dict[str, Any]], float] | None:
    try:
        with _disk_cache_path().open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    cached = payload.get(cache_key) if isinstance(payload, dict) else None
    if not isinstance(cached, dict):
        return None
    catalog = cached.get("catalog")
    expires_at = cached.get("expires_at")
    if not isinstance(catalog, dict):
        return None
    if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
        return None
    return catalog, float(expires_at)


def _disk_cache_keys() -> list[str]:
    """Every key persisted in the disk cache, in insertion order. The in-memory
    dict is empty after a restart, so a cold process must learn which keys the
    previous process wrote from the file itself (#131240)."""
    try:
        with _disk_cache_path().open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, TypeError):
        return []
    return list(payload) if isinstance(payload, dict) else []


def _save_disk_catalog(
    cache_key: str,
    result: dict[str, dict[str, Any]],
    *,
    expires_at: float,
) -> None:
    if not result:
        return
    path = _disk_cache_path()
    try:
        with _disk_cache_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open(encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError, TypeError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            payload[cache_key] = {"catalog": result, "expires_at": expires_at}
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(tmp, path)
    except OSError:
        # A stale file is then indistinguishable from a warm one without this line.
        logging.getLogger(__name__).debug("pricing disk cache write failed for %s", cache_key, exc_info=True)
        return


def _cached_catalog(cache_key: str) -> Optional[dict[str, dict[str, Any]]]:
    """The cached catalog for *cache_key*, or None to go fetch it."""
    with _pricing_cache_lock:
        cached = _pricing_cache.get(cache_key)
        if cached is None:
            # The in-memory dict is empty after a restart: the previous process persisted
            # the catalog under the same key (#131240). One disk lookup per key per home; the
            # deadline rehydrates with the catalog so an expired entry never answers.
            home_key = str(_disk_cache_path())
            if (home_key, cache_key) not in _disk_cache_checked:
                _disk_cache_checked.add((home_key, cache_key))
                loaded = _load_disk_catalog(cache_key)
                if loaded is not None:
                    loaded_catalog, expires_at = loaded
                    remaining = expires_at - time.time()
                    if remaining > 0:
                        _pricing_cache_retry_after[cache_key] = time.monotonic() + remaining
                        _pricing_cache[cache_key] = loaded_catalog
                        cached = loaded_catalog
        if cached is None:
            return None
        retry_after = _pricing_cache_retry_after.get(cache_key)
        if retry_after is not None and time.monotonic() >= retry_after:
            _pricing_cache.pop(cache_key, None)
            _pricing_cache_retry_after.pop(cache_key, None)
            return None
        return cached


def _cache_catalog(
    cache_key: str,
    result: dict[str, dict[str, Any]],
    ttl_seconds: Optional[float] = None,
) -> dict[str, dict[str, Any]]:
    """Cache a catalog result, giving an empty one an expiry. *ttl_seconds* expires a non-empty
    result too — only for a catalog whose contents depend on server-side state the client cannot
    observe (an org's model policy can change while a long-lived process holds the entry).
    Entries past their deadline are dropped here as the reader would: a rotated credential's
    catalog is otherwise never read again and stays resident for the life of the process."""
    with _pricing_cache_lock:
        now = time.monotonic()
        for key, deadline in list(_pricing_cache_retry_after.items()):
            if now >= deadline:
                _pricing_cache.pop(key, None)
                _pricing_cache_retry_after.pop(key, None)
        _pricing_cache[cache_key] = result
        if not result:
            _pricing_cache_retry_after[cache_key] = now + _FAILED_CATALOG_TTL_SECONDS
        elif ttl_seconds:
            _pricing_cache_retry_after[cache_key] = now + ttl_seconds
        else:
            _pricing_cache_retry_after.pop(cache_key, None)
        if result:
            _save_disk_catalog(
                cache_key,
                result,
                expires_at=time.time() + (ttl_seconds if ttl_seconds else _DISK_CATALOG_TTL_SECONDS),
            )
    return result


# NUL cannot appear in a URL, so this cannot collide with a real base URL.
_PRICING_AUTH_KEY_PREFIX = "\x00auth:"


def _pricing_auth_fingerprint(api_key: str | None) -> str:
    """Cache-key suffix identifying the credential a catalog was read with: a governed endpoint
    answers each token with the catalog its org may reach, so two credentials cannot share an
    entry. blake2b for fingerprinting only (same rationale as ``_custom_endpoint_fingerprint``)."""
    if not api_key:
        return ""
    import hashlib

    digest = hashlib.blake2b(api_key.encode("utf-8", errors="replace"), digest_size=8)
    return _PRICING_AUTH_KEY_PREFIX + digest.hexdigest()


def cached_nous_row(base_url: str, api_key: str | None, model: str) -> Optional[dict[str, Any]]:
    """*model*'s row in the unexpired Nous catalog read with this key; never fetches."""
    key = _strip_v1(base_url.rstrip("/")) + _pricing_auth_fingerprint(api_key)
    return (_cached_catalog(key) or {}).get(model)


def peek_cached_pricing(base_url: str) -> dict[str, dict[str, Any]]:
    """Pricing already cached for *base_url* (with or without ``/v1``), or ``{}``; never fetches.
    Prefers an authenticated catalog, scanning newest first (callers hold no credential) and
    skipping expired entries so a rotated credential does not answer from its predecessor's."""
    root = _strip_v1((base_url or "").rstrip("/"))
    authed_prefix = root + _PRICING_AUTH_KEY_PREFIX
    for key in reversed(list(_pricing_cache)):
        if key.startswith(authed_prefix):
            cached = _cached_catalog(key)
            if cached:
                return cached
    return _cached_catalog(root) or {}


def pricing_fetch_suppressed(base_url: str) -> bool:
    """A fetch for *base_url* failed recently and its empty result is still cached, so re-fetching now
    returns that ``{}`` without dialing (see ``_cache_catalog``). Lets a caller that would otherwise
    start a background refresh on a cold peek skip it for the rest of the failure window."""
    root = _strip_v1((base_url or "").rstrip("/"))
    now = time.monotonic()
    return any(
        _pricing_cache.get(key) == {} and _pricing_cache_retry_after.get(key, 0.0) > now
        for key in list(_pricing_cache)
        if key == root or key.startswith(root + _PRICING_AUTH_KEY_PREFIX)
    )


def _strip_v1(url: str) -> str:
    return url[:-3].rstrip("/") if url.endswith("/v1") else url


def _format_price_per_mtok(per_token_str: str) -> str:
    """Per-token price string → $/Mtok string. Always 2 decimals so right-justified prices align;
    sub-cent prices (deep-discount cache-hit promos) widen precision until the value shows, keep
    one extra digit and trim trailing zeros instead of collapsing to "$0.00"."""
    try:
        val = float(per_token_str)
    except (TypeError, ValueError):
        return "?"
    if val == 0:
        return "free"
    per_m = val * 1_000_000
    text = f"{per_m:.2f}"
    if per_m < 0.01:
        prec = 3
        while prec < 12 and round(per_m, prec) == 0:
            prec += 1
        text = f"{per_m:.{min(prec + 1, 12)}f}".rstrip("0").rstrip(".")
    return f"${text}"


def _price_float(raw: Any, *, positive: bool) -> float | None:
    """*raw* as a finite float (> 0, or >= 0 when not *positive*); None when unset/invalid/NaN."""
    if raw in (None, ""):
        return None
    try:
        n = float(raw)
    except (TypeError, ValueError):
        return None
    if n != n or (n <= 0 if positive else n < 0):
        return None
    return n


def _sale_pct(current: Any, original: Any) -> int | None:
    """Percent discount when *current* is strictly below *original* (both positive finite)."""
    cur, orig = _price_float(current, positive=True), _price_float(original, positive=True)
    if cur is None or orig is None or cur >= orig:
        return None
    return round((1.0 - (cur / orig)) * 100)


def compute_sale_discount(prompt: str, completion: str, original: Any) -> tuple[int, str, str] | None:
    """Sale chrome from gateway ``pricing.original`` (Nous Portal only; callers gate on the provider
    and opted in via ``include_sale_original=True``): ``(discount_percent, was_prompt_raw,
    was_completion_raw)`` when ``original`` is a dict and the current prompt (fallback: completion)
    rate is strictly below the original. Free / $0 models get a flat 100% off, with "was" prices
    only when the gateway served an original (a natively-free stealth model gets bare "-100%")."""
    orig_dict = original if isinstance(original, dict) else {}
    was_prompt = orig_dict.get("prompt")
    was_completion = orig_dict.get("completion")
    was_prompt_str = str(was_prompt) if was_prompt not in (None, "") else ""
    was_completion_str = str(was_completion) if was_completion not in (None, "") else ""

    if _price_float(prompt, positive=False) == 0 and _price_float(completion, positive=False) in (0, None):
        return (100, was_prompt_str, was_completion_str)

    if not isinstance(original, dict) or (not was_prompt_str and not was_completion_str):
        return None

    pct = _sale_pct(prompt, was_prompt)
    if pct is not None:
        return (pct, was_prompt_str, was_completion_str) if pct >= 1 else None
    pct = _sale_pct(completion, was_completion)
    if pct is not None:
        return (pct, was_prompt_str, was_completion_str) if pct >= 1 else None
    return None


def _get_json(url: str, headers: dict[str, str], timeout: float, opener=None) -> Optional[dict]:
    """GET *url* as JSON via the origin's catalog opener (or *opener*); None on any failure."""
    from hermes_cli.models import _urlopen_model_catalog_request

    try:
        req = urllib.request.Request(url, headers=headers)
        with (opener or _urlopen_model_catalog_request)(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def _pricing_entry(pricing: dict, prompt_key: str = "prompt", completion_key: str = "completion") -> dict[str, Any]:
    """Picker-shape ``{prompt, completion[, input_cache_read, input_cache_write]}`` from a catalog
    ``pricing`` block whose cache fields already use the hermes names."""
    entry: dict[str, Any] = {
        "prompt": str(pricing.get(prompt_key, "")),
        "completion": str(pricing.get(completion_key, "")),
    }
    for key in ("input_cache_read", "input_cache_write"):
        if pricing.get(key):
            entry[key] = str(pricing[key])
    return entry


def _per_token(per_mtok: Any) -> str:
    """$/MTok → the per-token price string the picker expects."""
    return str(float(per_mtok) / 1_000_000)


def _catalog_items(payload: dict) -> list[dict]:
    return [item for item in payload.get("data", []) if isinstance(item, dict)]


def fetch_models_with_pricing(
    api_key: str | None = None,
    base_url: str = "https://openrouter.ai/api",
    timeout: float = 8.0,
    *,
    force_refresh: bool = False,
    include_sale_original: bool = False,
    cache_ttl_seconds: Optional[float] = None,
) -> dict[str, dict[str, Any]]:
    """Fetch ``/v1/models`` (any OpenRouter-compatible endpoint) → ``{model_id: {prompt, completion,
    ...}}``, cached per *base_url* and per credential so one caller's catalog never answers
    another's read. *include_sale_original* (Nous Portal only) copies the gateway's pre-discount
    ``pricing.original`` rates through as a nested ``original`` dict for sale chrome."""
    from hermes_cli.chat_catalog import catalog_item_is_generation
    from hermes_cli.models import _openrouter_model_supports_tools
    from hermes_cli.version_info import hermes_user_agent
    url_root = (base_url or "").rstrip("/")
    cache_key = url_root + _pricing_auth_fingerprint(api_key)
    if not force_refresh:
        cached = _cached_catalog(cache_key)
        if cached is not None:
            return cached

    url = url_root + "/v1/models"
    headers = {"Accept": "application/json", "User-Agent": hermes_user_agent()}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = _get_json(url, headers, timeout)
    if payload is None:
        return _cache_catalog(cache_key, {})

    # Same document the reasoning-capability fetch would pull — mirror it so a later hot-path
    # lookup (and the next process) has an answer without its own round-trip.
    _seed_reasoning_caps(url, payload.get("data"))

    result: dict[str, dict[str, Any]] = {}
    for item in payload.get("data", []):
        mid, pricing = item.get("id"), item.get("pricing")
        if mid and isinstance(pricing, dict):
            entry = _pricing_entry(pricing)
            # Sale chrome is Nous Portal-only; never copy pricing.original for other catalogs.
            original = pricing.get("original") if include_sale_original else None
            if isinstance(original, dict):
                orig_entry = {key: str(original[key]) for key in ("prompt", "completion", "input_cache_read", "input_cache_write")
                              if original.get(key) not in (None, "")}
                if orig_entry.get("prompt") or orig_entry.get("completion"):
                    entry["original"] = orig_entry
            # Nous Portal-only: the gateway bills this row to a subscription the account holds, not to credits.
            if include_sale_original and item.get("billing_mode") == "subscription":
                entry["billing_mode"] = "subscription"
            # Usage-window callers only (only they ever get it): the gateway's cost multiplier against
            # one base model, already rounded. ``usage_level`` / ``top_tier`` are ignored.
            if include_sale_original:
                from hermes_cli.model_picker_usage import usage_multiplier
                if (multiplier := usage_multiplier(item)) is not None:
                    entry["usage_multiplier"] = multiplier
            # Nous only: the catalog's display name, so a limit line can name a model the way the
            # picker does ("Model A", not the routed id). Sanitized: limit lines print it in a terminal.
            if include_sale_original and (name := _display_text(item.get("name"))) and name != mid:
                entry["name"] = name
            # Nous Portal-only: on-sale rows join the picker, which must not offer a tool-less model.
            if include_sale_original and not _openrouter_model_supports_tools(item):
                entry["tools"] = False
            # ...nor an image/video generation model (the chat-catalog rule, applied to the row itself).
            if include_sale_original and catalog_item_is_generation(item):
                entry["generation"] = True
            result[mid] = entry

    # Usage-window callers only: the base model the multipliers are against, named beside ``data``
    # (``{"model_id", "name"}``), kept with this catalog entry (same key, same lifetime).
    if include_sale_original:
        _remember_usage_basis(cache_key, payload.get("usage_basis"))
    return _cache_catalog(cache_key, result, cache_ttl_seconds)


# The gateway's ``usage_basis`` per catalog cache key (Nous only), read with that catalog.
_usage_basis_by_catalog: dict[str, dict[str, str]] = {}


# The basis id/name are portal-sent free text printed verbatim in the CLI and TUI pickers: capped so a
# long one cannot break the layout (control characters are stripped first, ``_display_text``).
_USAGE_BASIS_TEXT_MAX = 64


def _display_text(value: Any, limit: int = _USAGE_BASIS_TEXT_MAX) -> str:
    """*value* made safe to print in a terminal: ANSI sequences, control characters and invisible Unicode
    tag characters removed, whitespace collapsed to single spaces, capped at *limit* characters. ``""`` for a
    non-string or when nothing printable is left."""
    if not isinstance(value, str):
        return ""
    from utils.text import sanitize_display_text, strip_unicode_tags
    text = " ".join(strip_unicode_tags(sanitize_display_text(value)).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _remember_usage_basis(cache_key: str, value: Any) -> None:
    """Keep ``{"model_id", "name"}`` for *cache_key*, sanitized for display; drop it when absent, malformed or
    empty once sanitized."""
    model_id = _display_text(value.get("model_id")) if isinstance(value, dict) else ""
    if not model_id:
        _usage_basis_by_catalog.pop(cache_key, None)
        return
    _usage_basis_by_catalog[cache_key] = {
        "model_id": model_id,
        "name": _display_text(value.get("name")) or model_id,
    }


def nous_usage_basis() -> Optional[dict[str, str]]:
    """``{"model_id", "name"}`` the caller's cached Nous catalog was priced against (window plans), or
    None. Cache-only: reads what the last ``/v1/models`` fetch for the current credential returned."""
    from hermes_cli.models import _pricing_profile_key
    cache_key = _pricing_provider_cache_keys.get((_pricing_profile_key(), "nous"))
    if cache_key is None or _cached_catalog(cache_key) is None:
        return None
    return _usage_basis_by_catalog.get(cache_key)


def fetch_ai_gateway_pricing(timeout: float = 8.0, *, force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """Vercel AI Gateway /v1/models pricing, translating its ``input`` / ``output`` field names to
    the picker's ``prompt`` / ``completion`` (cache read/write names already match)."""
    from hermes_constants import AI_GATEWAY_BASE_URL

    cache_key = AI_GATEWAY_BASE_URL.rstrip("/")
    if not force_refresh:
        cached = _cached_catalog(cache_key)
        if cached is not None:
            return cached

    payload = _get_json(f"{cache_key}/models", {"Accept": "application/json"}, timeout, opener=urllib.request.urlopen)
    if payload is None:
        return _cache_catalog(cache_key, {})

    result: dict[str, dict[str, str]] = {}
    for item in _catalog_items(payload):
        mid, pricing = item.get("id"), item.get("pricing")
        if mid and isinstance(pricing, dict):
            result[mid] = _pricing_entry(pricing, "input", "output")
    return _cache_catalog(cache_key, result)


def _scoped_env(name: str) -> str:
    """Provider key/base-URL read through the profile secret scope (never another profile's env)."""
    from hermes_cli.model_switch import _scoped_key_env
    return _scoped_key_env(name)


def _resolve_openrouter_api_key() -> str:
    """Best-effort OpenRouter API key for pricing fetch."""
    return _scoped_env("OPENROUTER_API_KEY")


_DEFAULT_NOUS_INFERENCE_BASE = "https://inference-api.nousresearch.com"


def _resolve_nous_pricing_credentials() -> tuple[str, str]:
    """``(api_key, base_url)`` for Nous Portal pricing; base_url is the bare origin (no ``/v1``).
    Precedence mirrors runtime credential resolution: ``NOUS_INFERENCE_BASE_URL`` (staging /
    preview) → resolved credential ``base_url`` → production default. Without the override a
    staging profile's sale ``pricing.original`` would never reach the pickers."""
    try:
        from hermes_cli.auth import _nous_inference_env_override

        env_base = _nous_inference_env_override()
    except Exception:
        env_base = None
    api_key = creds_base = ""
    try:
        from hermes_cli.anon_challenge import background_caller
        from hermes_cli.auth import resolve_nous_runtime_credentials

        with background_caller():  # a pricing read never opens a free-tier challenge
            creds = resolve_nous_runtime_credentials()
        if creds:
            api_key = creds.get("api_key", "") or ""
            creds_base = (creds.get("base_url", "") or "").strip()
    except Exception:
        pass
    base_url = (env_base or creds_base or _DEFAULT_NOUS_INFERENCE_BASE).rstrip("/")
    base_url = base_url.removesuffix("/v1")
    return (api_key, base_url)


# How long a Nous catalog stays trusted. Its contents depend on the org's policy, which an admin
# can change at any time and the client cannot observe, so a long-lived process must re-ask.
# Other providers' catalogs carry no such state and keep the default no-expiry caching.
_NOUS_CATALOG_TTL_SECONDS = 300.0


def _fetch_nous_pricing(api_key: str, base_url: str, *, force_refresh: bool) -> dict[str, dict[str, Any]]:
    """Shared by pricing and policy lookups so both read one cache entry."""
    return fetch_models_with_pricing(
        api_key=api_key,
        base_url=base_url,
        force_refresh=force_refresh,
        include_sale_original=True,  # Sale chrome (pricing.original) is Nous Portal-only.
        cache_ttl_seconds=_NOUS_CATALOG_TTL_SECONDS,
    )


def nous_policy_allowed_ids(*, force_refresh: bool = False) -> Optional[set[str]]:
    """The Nous model ids the caller's org may reach (keys of an authenticated ``GET /v1/models``,
    which omits policy-blocked rows), or ``None`` to not filter: no policy (or a token too old to
    say), an anonymous read (unfiltered catalog), or an empty read (a fetch failure, not an org
    that may reach nothing)."""
    try:
        from hermes_cli.nous_account import nous_policy_present

        if nous_policy_present() is not True:
            return None
    except Exception:
        return None

    api_key, base_url = _resolve_nous_pricing_credentials()
    if not api_key or not base_url:
        return None
    return set(_fetch_nous_pricing(api_key, base_url, force_refresh=force_refresh)) or None


# Past this size an allowed set reads as a whole catalog rather than an allowlist, and is not
# worth showing in place of an empty picker.
_NOUS_POLICY_APPEND_MAX = 64


def restrict_to_nous_policy(
    model_ids: list[str],
    allowed: Optional[set[str]],
    *,
    rescue_empty: bool = False,
) -> list[str]:
    """*model_ids* narrowed to *allowed*, preserving order. A ``:free`` sibling is kept when its
    base model is reachable (the gateway admits a row when any requestable id passes); over-listing
    costs a 403 from the authoritative gate, hiding a servable row is unrecoverable client-side.
    *rescue_empty*: an allowlist naming only models the curated manifest lacks would leave an empty
    picker — worse than no filter — so return the allowlist itself. Opt-in per list: an already-
    empty list (a paid tier's gated models) means "nothing to gate", not "nothing survived"."""
    if not allowed:
        return list(model_ids)
    kept = [mid for mid in model_ids if mid in allowed or mid.split(":", 1)[0] in allowed]
    if rescue_empty and not kept and len(allowed) <= _NOUS_POLICY_APPEND_MAX:
        return sorted(allowed)
    return kept


def _remember_provider_cache_key(provider: str, cache_key: str) -> None:
    from hermes_cli.models import _pricing_profile_key
    _pricing_provider_cache_keys[(_pricing_profile_key(), provider)] = cache_key


def _openrouter_pricing_cache_key(api_key: str) -> str:
    """The key ``fetch_models_with_pricing`` writes OpenRouter's catalog under for *api_key*."""
    return _OPENROUTER_PRICING_BASE + _pricing_auth_fingerprint(api_key)


def _fetch_openrouter_pricing(*, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    return fetch_models_with_pricing(
        api_key=_resolve_openrouter_api_key(),
        base_url=_OPENROUTER_PRICING_BASE,
        force_refresh=force_refresh,
    )


def _fetch_ai_gateway_pricing_for_provider(*, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    _remember_provider_cache_key("ai-gateway", _ai_gateway_pricing_scope())
    return fetch_ai_gateway_pricing(force_refresh=force_refresh)


def _fetch_novita_pricing_for_provider(*, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    _remember_provider_cache_key("novita", _novita_pricing_scope())
    return _fetch_novita_pricing(force_refresh=force_refresh)


def _kilo_pricing_scope() -> str:
    """The kilocode provider profile's gateway base (``KILOCODE_BASE_URL`` overrides it) —
    the endpoint the doctor connectivity probe and chat requests already use, so pricing reads
    the same server the user is actually wired to."""
    from providers import get_provider_profile

    base_url = (
        _scoped_env("KILOCODE_BASE_URL")
        or getattr(get_provider_profile("kilocode"), "base_url", "")
        or ""
    )
    return base_url.rstrip("/").removesuffix("/v1")


def _fetch_kilocode_pricing(timeout: float = 8.0, *, force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """Kilo Gateway ``{base}/models`` pricing (public OpenRouter-shaped catalog — per-token
    ``prompt``/``completion``/``input_cache_read`` strings, no key required, attached best-effort
    so an authenticated read also carries the key), cached on the catalog URL.

    ``isFree`` is the explicit free flag the picker badge needs — authoritative over the
    rates, because a free router (``kilo-auto/free``) can carry non-zero underlying pricing.
    The gateway's ``-1`` rate sentinel means "varies" (auto-router models); no price is shown
    rather than a fabricated one, so such rows are skipped.
    """
    from hermes_cli.version_info import hermes_user_agent

    cache_key = _kilo_pricing_scope()
    if not cache_key:
        return {}
    if not force_refresh:
        cached = _cached_catalog(cache_key)
        if cached is not None:
            return cached

    headers = {"Accept": "application/json", "User-Agent": hermes_user_agent()}
    api_key = _scoped_env("KILOCODE_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = _get_json(cache_key + "/models", headers, timeout)
    if payload is None:
        return _cache_catalog(cache_key, {})

    result: dict[str, dict[str, str]] = {}
    for item in _catalog_items(payload):
        mid, pricing = item.get("id"), item.get("pricing")
        if not mid or not isinstance(pricing, dict):
            continue
        entry = _pricing_entry(pricing)
        if item.get("isFree"):
            entry["prompt"] = entry["completion"] = "0"
            entry.pop("input_cache_read", None)
        # The gateway's ``-1`` sentinel means "rate varies" (auto-router models); no price is
        # shown rather than a fabricated one. _price_float also drops any other unusable value
        # (blank / non-numeric), so a malformed row cannot poison the rest of the catalog.
        if _price_float(entry["prompt"], positive=False) is None or _price_float(entry["completion"], positive=False) is None:
            continue
        if entry:
            result[str(mid)] = entry

    return _cache_catalog(cache_key, result)


def _fetch_fireworks_pricing_for_provider(*, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    _remember_provider_cache_key("fireworks", _FIREWORKS_PRICING_KEY)
    return _fireworks_pricing_from_models_dev(force_refresh=force_refresh)


def _fetch_kilocode_pricing_for_provider(*, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    _remember_provider_cache_key("kilocode", _kilo_pricing_scope())
    return _fetch_kilocode_pricing(force_refresh=force_refresh)


def _fetch_nous_pricing_for_provider(*, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    api_key, base_url = _resolve_nous_pricing_credentials()
    if not base_url:
        return {}
    # Register the SAME key fetch_models_with_pricing writes (base + credential fingerprint):
    # _cached_only_pricing resolves cache entries through this map, and a logged-in account's
    # catalog lands under the fingerprinted key — a bare base here meant the picker's
    # cached_only read never saw the rows the prewarm filled (review on #132015).
    # pricing_cache_scope's last-resort fallback reads this value too; there it serves only as
    # an identity token for the prewarm single-flight, where including the credential is
    # equally correct (a key rotation means a new catalog and deserves a fresh worker).
    _remember_provider_cache_key("nous", base_url.rstrip("/") + _pricing_auth_fingerprint(api_key))
    return _fetch_nous_pricing(api_key, base_url, force_refresh=force_refresh)


_OPENROUTER_PRICING_BASE = "https://openrouter.ai/api"
_FIREWORKS_PRICING_KEY = "models.dev/fireworks"


def _ai_gateway_pricing_scope() -> str:
    from hermes_constants import AI_GATEWAY_BASE_URL
    return AI_GATEWAY_BASE_URL.rstrip("/")


def _novita_pricing_scope() -> str:
    return (_scoped_env("NOVITA_BASE_URL") or "https://api.novita.ai/openai/v1").rstrip("/")


def get_cached_nous_inference_base_url() -> str:
    """The profile's persisted Nous endpoint (bare origin, no ``/v1``) without refreshing auth."""
    try:
        from hermes_cli.auth import (
            _load_auth_store, _load_provider_state, _optional_base_url, _validate_nous_inference_url_from_network,
        )

        state = _load_provider_state(_load_auth_store(), "nous") or {}
        url = _validate_nous_inference_url_from_network(_optional_base_url(state.get("inference_base_url"))) or ""
        return url.rstrip("/").removesuffix("/v1")
    except Exception:
        return ""


# Static endpoint identity per provider; dynamic ones (deepinfra, nous) are resolved in pricing_cache_scope.
_STATIC_PRICING_SCOPES = {
    "openrouter": lambda: _OPENROUTER_PRICING_BASE,
    "ai-gateway": _ai_gateway_pricing_scope,
    "novita": _novita_pricing_scope,
    "kilocode": _kilo_pricing_scope,
    "fireworks": lambda: _FIREWORKS_PRICING_KEY,
}


def resolve_pricing_provider(provider: str, *, base_url: str = "") -> str:
    """Return the canonical pricing source for a provider, or ``""`` when unproven.

    A ``custom:<name>`` inventory slug identifies a user configuration entry, not its upstream.
    It can deliberately shadow a canonical name while pointing at a proxy, so custom entries may
    use pricing only when their concrete endpoint is recognized as that canonical upstream.
    """
    from hermes_cli.models import normalize_provider

    normalized = normalize_provider(provider)
    if not normalized.startswith("custom:"):
        return normalized
    if not base_url:
        return ""
    try:
        from agent.model_metadata import _URL_TO_PROVIDER, _infer_provider_from_url
        from providers import get_provider_profile
        from utils import base_url_host_matches, base_url_hostname

        inferred = _infer_provider_from_url(base_url)
        profile = get_provider_profile(inferred) if inferred else None
    except Exception:
        return ""
    # Pricing is a trust boundary: beyond ``_infer_provider_from_url``'s host-or-subdomain match,
    # require a host-specific table entry. A profile's claimed hosts count only when named exactly.
    claimed = (*profile.hostnames, *profile.metadata_hostnames) if profile is not None else ()
    if not inferred or not (base_url_hostname(base_url) in claimed or any(
        provider == inferred and base_url_host_matches(base_url, host)
        for host, provider in _URL_TO_PROVIDER.items()
    )):
        return ""
    return normalize_provider(inferred)


def pricing_cache_scope(
    provider: str, *, base_url: str = "", current_provider: str = "", current_base_url: str = ""
) -> str:
    """The current endpoint identity a provider's pricing cache is keyed on. Resolves local configuration
    only, never fetches: picker prewarm single-flight uses it so an endpoint rotation can start a new
    worker while the previous endpoint is still slow or unreachable."""
    from hermes_cli.models import _deepinfra_catalog_url, _pricing_profile_key, normalize_provider
    normalized = resolve_pricing_provider(provider, base_url=base_url)
    static = _STATIC_PRICING_SCOPES.get(normalized)
    if static:
        return static()
    if normalized == "deepinfra":
        return _deepinfra_catalog_url()[0]
    if normalized == "nous":
        try:
            from hermes_cli.auth import _nous_inference_env_override

            env_base = _nous_inference_env_override()
        except Exception:
            env_base = None
        if env_base:
            return env_base.rstrip("/").removesuffix("/v1")
        if normalize_provider(current_provider) == "nous" and current_base_url:
            return current_base_url.rstrip("/").removesuffix("/v1")
        persisted_base = get_cached_nous_inference_base_url()
        if persisted_base:
            return persisted_base
        return _pricing_provider_cache_keys.get((_pricing_profile_key(), normalized), _DEFAULT_NOUS_INFERENCE_BASE)
    return ""


def _cached_only_nous_pricing() -> dict[str, dict[str, str]]:
    """The persisted Nous catalog for this profile's endpoint, without any I/O.

    The nous cache key is dynamic (base + credential fingerprint), and the map that
    remembers it is process-local — after a backend restart a normal picker open
    (``cached_only``) could not name the entry the previous process persisted (#131240).
    Resolve the endpoint through ``pricing_cache_scope`` (config/persisted auth only,
    never a fetch) and serve what the disk holds for that base — authenticated entries
    newest-first, exactly ``peek_cached_pricing`` semantics — with the TTL enforced by
    ``_cached_catalog`` so an expired org-policy allowlist never answers. The fetcher
    may have keyed with the ``/v1`` suffix its caller passed, so both spellings match.
    """
    scope = pricing_cache_scope("nous")
    if not scope:
        return {}
    roots = {scope.rstrip("/"), _strip_v1(scope.rstrip("/"))}
    for key in reversed(_disk_cache_keys()):
        if any(key == root or key.startswith(root + _PRICING_AUTH_KEY_PREFIX) for root in roots):
            cached = _cached_catalog(key)
            if cached:
                return cached
    return {}


def _cached_only_pricing(normalized: str) -> dict[str, dict[str, str]]:
    """Process-resident pricing for *normalized* without any provider I/O."""
    from hermes_cli.models import _deepinfra_catalog_cache, _deepinfra_catalog_url, _pricing_profile_key
    if normalized == "deepinfra":
        cache_key, _url = _deepinfra_catalog_url()
        if cache_key in _deepinfra_catalog_cache:
            return _fetch_deepinfra_pricing()
        # A restart cleared the raw catalog cache; the derived pricing the previous
        # process cached under the same key survives on disk (#131240).
        return _cached_catalog(cache_key) or {}
    if normalized == "openrouter":
        # The entry the fetch writes for this profile's CURRENT key: never the bare endpoint an
        # anonymous fetch filled, nor a rotated-away key's catalog.
        return _cached_catalog(_openrouter_pricing_cache_key(_resolve_openrouter_api_key())) or {}
    cache_key = _pricing_provider_cache_keys.get((_pricing_profile_key(), normalized))
    if cache_key is None and normalized in ("ai-gateway", "novita", "fireworks"):
        cache_key = _STATIC_PRICING_SCOPES[normalized]()
    cached = (_cached_catalog(cache_key) or {}) if cache_key else {}
    if cached or normalized != "nous":
        return cached
    # The key map is process-local and cold after a restart; the disk cache still
    # names the entry the previous process wrote for this profile's endpoint.
    return _cached_only_nous_pricing()


def get_pricing_for_provider(
    provider: str, *, base_url: str = "", force_refresh: bool = False, cached_only: bool = False
) -> dict[str, dict[str, str]]:
    """Return live pricing for providers that support it (openrouter, nous, ai-gateway, novita,
    deepinfra, fireworks, kilocode); ``{}`` for everything else. ``cached_only`` never starts
    provider I/O: normal picker opens use it so cold endpoints cannot hold the response path,
    while a background prewarm fills the same caches for later opens."""
    normalized = resolve_pricing_provider(provider, base_url=base_url)
    if cached_only:
        return _cached_only_pricing(normalized)
    fetcher = _PRICING_FETCHERS.get(normalized)
    return fetcher(force_refresh=force_refresh) if fetcher else {}


def _fireworks_pricing_from_models_dev(*, force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """Fireworks picker pricing from the models.dev registry cache (``fetch_models_dev()`` keeps a
    shared in-memory + disk cache, 1h TTL) — a pure dict transform, no per-render network call."""
    cache_key = "models.dev/fireworks"
    if not force_refresh:
        cached = _cached_catalog(cache_key)
        if cached is not None:
            return cached

    result: dict[str, dict[str, str]] = {}
    try:
        from agent.models_dev import _get_provider_models

        for mid, entry in (_get_provider_models("fireworks") or {}).items():
            cost = entry.get("cost") if isinstance(entry, dict) else None
            if not isinstance(cost, dict):
                continue
            inp, out = cost.get("input"), cost.get("output")
            if inp is None and out is None:
                continue
            row = {"prompt": _per_token(inp or 0), "completion": _per_token(out or 0)}
            if cost.get("cache_read"):
                row["input_cache_read"] = _per_token(cost["cache_read"])
            result[str(mid)] = row
    except Exception:
        result = {}

    return _cache_catalog(cache_key, result)


def _fetch_novita_pricing(timeout: float = 8.0, *, force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """NovitaAI /v1/models pricing (per-million prices in units of 0.0001 USD → per-token strings),
    cached on the resolved base URL so menu renders don't re-hit the network."""
    from hermes_cli.version_info import hermes_user_agent
    api_key = _scoped_env("NOVITA_API_KEY")
    if not api_key:
        return {}

    cache_key = (_scoped_env("NOVITA_BASE_URL") or "https://api.novita.ai/openai/v1").rstrip("/")
    if not force_refresh:
        cached = _cached_catalog(cache_key)
        if cached is not None:
            return cached

    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json", "User-Agent": hermes_user_agent()}
    payload = _get_json(cache_key + "/models", headers, timeout)
    if payload is None:
        return _cache_catalog(cache_key, {})

    result: dict[str, dict[str, str]] = {}
    for item in _catalog_items(payload):
        mid = item.get("id")
        inp, out = item.get("input_token_price_per_m"), item.get("output_token_price_per_m")
        if not mid or (inp is None and out is None):
            continue
        result[str(mid)] = {
            "prompt": str(float(inp or 0) / 10_000 / 1_000_000),
            "completion": str(float(out or 0) / 10_000 / 1_000_000),
        }

    return _cache_catalog(cache_key, result)


def _fetch_deepinfra_pricing(timeout: float = 5.0, *, force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """DeepInfra chat-model pricing: ``input_tokens`` / ``output_tokens`` / ``cache_read_tokens`` in
    $/MTok → per-token ``prompt`` / ``completion`` / ``input_cache_read`` (cached by the by-tag
    helper). The derived per-model pricing is also cached under the catalog's cache key, so a
    restart-warmed picker read can price the row without the raw catalog (#131240)."""
    from hermes_cli.models import _deepinfra_catalog_url, _fetch_deepinfra_models_by_tag
    cache_key, _url = _deepinfra_catalog_url()
    if not force_refresh:
        cached = _cached_catalog(cache_key)
        if cached:
            return cached
    items = _fetch_deepinfra_models_by_tag("chat", timeout=timeout, force_refresh=force_refresh)
    result: dict[str, dict[str, str]] = {}
    for item in items or []:
        metadata = item.get("metadata") or {}
        pricing = metadata.get("pricing") if isinstance(metadata, dict) else None
        if not isinstance(pricing, dict):
            continue
        entry = {
            ours: _per_token(pricing[theirs])
            for theirs, ours in (("input_tokens", "prompt"), ("output_tokens", "completion"), ("cache_read_tokens", "input_cache_read"))
            if pricing.get(theirs) is not None
        }
        if entry:
            result[item["id"]] = entry
    return _cache_catalog(cache_key, result) if result else result


_PRICING_FETCHERS = {
    "openrouter": _fetch_openrouter_pricing,
    "ai-gateway": _fetch_ai_gateway_pricing_for_provider,
    "novita": _fetch_novita_pricing_for_provider,
    "deepinfra": _fetch_deepinfra_pricing,
    "fireworks": _fetch_fireworks_pricing_for_provider,
    "kilocode": _fetch_kilocode_pricing_for_provider,
    "nous": _fetch_nous_pricing_for_provider,
}
