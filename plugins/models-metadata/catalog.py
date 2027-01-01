"""Live provider model listings from the provider's `/models` API, cached for 24 hours.

Hermes' model pickers ship curated (hardcoded) listings per provider. This module asks the
provider's own listing endpoint instead — through the provider profile Hermes already defines
(``providers.get_provider_profile`` -> ``fetch_models``), or a generic ``{base_url}/models``
probe for any endpoint Hermes has no profile for — and keeps the answer for 24 hours in
``$HERMES_HOME/models-metadata/live-models/``.

The cache key carries the route and a digest of the credential, never the credential itself.
Within the 24-hour TTL the listing is served without opening a socket. Past the TTL a refresh
is attempted and a stale copy is served only when the refresh fails. Nothing raises; every
failure is a warning plus an empty (or stale) listing.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

TTL_SECONDS = 24 * 60 * 60
TTL_HOURS = 24
_USER_AGENT = "hermes-cli/models-metadata"

# A listing item's own members, beyond the id and the envelope fields every listing repeats.
# Kept in the cache so selection can interpret them: context window, modality, capabilities.
_ENVELOPE_KEYS = frozenset({"id", "object", "created", "owned_by"})
_ID_KEYS = ("id", "name", "model")
_GENERATION_TYPES = frozenset({
    "image", "image_generation", "image-generation", "image-gen",
    "video", "video_generation", "video-generation", "video-gen",
})
_NON_CHAT_MODEL_TYPES = frozenset({
    "embedding", "embed", "embeddings", "rerank", "reranker", "retriever", "classifier",
    "image", "image_generation", "image-generation", "image-gen", "video",
    "video_generation", "video-generation", "video-gen", "audio", "tts", "asr", "speech",
    "ocr", "clip", "detector",
})
_CHAT_MODEL_TYPES = frozenset({
    "llm", "chat", "language", "text", "vlm", "vision", "multimodal", "vla", "reasoning",
})
# Name-shape fallback for a listing whose items carry no metadata at all: a model that is
# provably an embedding, rerank, detector or generation endpoint cannot serve a chat turn.
_NON_CHAT_ID_RE = re.compile(
    r"(?i)(?:^|[/_.-])(?:"
    r"embed[a-z0-9]*|embedqa[a-z0-9]*|rerank[a-z0-9]*|nvclip|clip|gliner[a-z0-9]*|"
    r"detect[a-z]*|whisper[a-z0-9]*|tts|asr|transcribe[a-z0-9]*|speech[a-z0-9]*|ocr|"
    r"image[-_.]?gen[a-z0-9]*|video[-_.]?gen[a-z0-9]*|stable[-_.]diffusion|sdxl|flux"
    r")(?=$|[/_.-])"
)
_CONTEXT_KEYS = (
    "context_window", "context_length", "max_model_len", "max_context_window",
    "context_size", "max_context_tokens", "max_input_tokens",
)


def _iso(timestamp: Optional[float]) -> str:
    if timestamp is None:
        return ""
    return datetime.fromtimestamp(float(timestamp), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hermes_home() -> Path:
    raw = os.environ.get("HERMES_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    try:
        from hermes_constants import get_hermes_home  # type: ignore

        return Path(get_hermes_home())
    except Exception:  # health: allow BLE001 -- hermes_constants absent outside Hermes; fall back to ~/.hermes
        return Path.home() / ".hermes"  # health: allow HX001 -- last-resort cache path when Hermes is not importable


def cache_dir() -> Path:
    return _hermes_home() / "models-metadata" / "live-models"


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in text.strip().lower()) or "provider"


def _env(name: str) -> str:
    """Read a credential/endpoint variable through Hermes' env precedence when available."""
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv  # type: ignore

        value = get_env_value_prefer_dotenv(name)
        if value:
            return str(value).strip()
    except Exception:  # health: allow BLE001 -- hermes_cli absent outside Hermes; read the process environment
        value = ""
    return str(os.environ.get(name, "") or "").strip()


def _normalize(provider: Optional[str]) -> str:
    text = str(provider or "").strip().lower()
    if not text:
        return ""
    try:
        from hermes_cli.models import normalize_provider  # type: ignore

        return normalize_provider(text) or text
    except Exception:  # health: allow BLE001 -- Hermes provider table absent; the bare lowercase id
        return text


def _profile(provider: str):
    if not provider:
        return None
    try:
        from providers import get_provider_profile  # type: ignore

        return get_provider_profile(provider)
    except Exception:  # health: allow BLE001 -- provider profiles are optional outside Hermes
        return None


def _profile_env_vars(profile) -> tuple[str, ...]:
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY  # type: ignore

        entry = PROVIDER_REGISTRY.get(getattr(profile, "name", ""))
        if entry is not None and getattr(entry, "api_key_env_vars", None):
            return tuple(entry.api_key_env_vars)
    except Exception:  # health: allow BLE001 -- auth registry absent outside Hermes; the profile's own env vars
        entry = None
    return tuple(getattr(profile, "env_vars", ()) or ())


def _resolve_route(provider: str, base_url: Optional[str]) -> dict[str, Any]:
    """Resolve endpoint + credential fingerprint for a provider.

    Hermes' provider registry/profile is authoritative when importable (the plugin runs inside
    Hermes); otherwise the conventional ``<PROVIDER>_API_KEY`` / ``<PROVIDER>_BASE_URL`` pair and
    the caller's ``base_url`` are used. This is what lets a provider Hermes has no hardcoded
    listing for still be listed from its own ``/models`` endpoint.
    """
    route: dict[str, Any] = {
        "provider": provider,
        "base_url": str(base_url or "").strip().rstrip("/"),
        "api_key": "",
        "api_mode": "",
        "auth_type": "",
        "profile": None,
        "warnings": [],
    }
    profile = _profile(provider)
    if profile is not None:
        route["profile"] = profile
        route["auth_type"] = str(getattr(profile, "auth_type", "") or "")
        route["api_mode"] = str(getattr(profile, "api_mode", "") or "")
        if not route["base_url"]:
            route["base_url"] = str(getattr(profile, "base_url", "") or "").strip().rstrip("/")
    if not route["base_url"] and provider:
        route["base_url"] = _env(f"{provider.upper().replace('-', '_')}_BASE_URL").rstrip("/")
    # Credential resolution: the same entry points Hermes' own model catalog uses.
    key = ""
    if provider:
        try:
            from hermes_cli.auth import resolve_api_key_provider_credentials  # type: ignore

            creds = resolve_api_key_provider_credentials(provider) or {}
            key = str(creds.get("api_key") or "").strip()
            if not route["base_url"]:
                route["base_url"] = str(creds.get("base_url") or "").strip().rstrip("/")
        except Exception:  # health: allow BLE001 -- credential resolver unavailable; fall through to env vars
            key = ""
    if not key and profile is not None:
        for var in _profile_env_vars(profile):
            if var.endswith("_URL") or var.endswith("_BASE_URL"):
                continue
            key = _env(var)
            if key:
                break
    if not key and provider:
        key = _env(f"{provider.upper().replace('-', '_')}_API_KEY")
    if not route["base_url"]:
        try:
            from hermes_cli.auth import PROVIDER_REGISTRY  # type: ignore

            entry = PROVIDER_REGISTRY.get(provider)
            if entry is not None:
                route["base_url"] = str(getattr(entry, "inference_base_url", "") or "").strip().rstrip("/")
        except Exception:  # health: allow BLE001 -- PROVIDER_REGISTRY is optional outside Hermes
            entry = None
    route["api_key"] = key
    return route


def _credential_digest(api_key: str) -> str:
    if not api_key:
        return "anon"
    return hashlib.blake2b(api_key.encode("utf-8", errors="replace"), digest_size=8).hexdigest()


def _cache_path(provider: str, base_url: str, api_mode: str, api_key: str) -> Path:
    identity = "|".join((provider, base_url, api_mode, _credential_digest(api_key)))
    digest = hashlib.blake2b(identity.encode("utf-8", errors="replace"), digest_size=6).hexdigest()
    return cache_dir() / f"{_slug(provider or 'endpoint')}-{digest}.json"


def _clean_item(item: Any) -> Optional[dict[str, Any]]:
    """One listing item as a JSON-safe dict: ``id`` plus its own metadata members."""
    if isinstance(item, str):
        model_id = item.strip()
        return {"id": model_id} if model_id else None
    if not isinstance(item, dict):
        return None
    raw = item.get("id", item.get("name", item.get("model")))
    if not isinstance(raw, str) or not raw.strip():
        return None
    out: dict[str, Any] = {"id": raw.strip()}
    for key, value in item.items():
        if key in _ID_KEYS:
            continue
        if isinstance(value, str) and len(value) > 512:
            value = value[:512]
        try:
            json.dumps(value)
        except Exception:  # health: allow BLE001 -- a non-JSON value is dropped, not fatal to the listing
            continue
        out[str(key)] = value
    return out


def _read_cache(path: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # health: allow BLE001 -- an absent or corrupt cache file is a cache miss
        return None
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return None
    if not isinstance(data.get("fetched_at"), (int, float)):
        return None
    data["models"] = [str(m) for m in data["models"] if isinstance(m, (str, int, float))]
    raw_items = data.get("items")
    items = [c for c in (_clean_item(i) for i in raw_items) if c] if isinstance(raw_items, list) else []
    if not items:
        items = [c for c in (_clean_item(m) for m in data["models"]) if c]
    data["items"] = items
    return data


def _write_cache(path: Path, entry: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entry, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:  # health: allow BLE001 -- a failed cache write leaves the listing served uncached
        return


def _parse_listing_items(payload: Any) -> list[dict[str, Any]]:
    items: Any = None
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("data")
        if not isinstance(items, list):
            items = payload.get("models")
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        cleaned = _clean_item(item)
        if cleaned and cleaned["id"] not in seen:
            seen.add(cleaned["id"])
            out.append(cleaned)
    return out


def _parse_listing(payload: Any) -> list[str]:
    return [item["id"] for item in _parse_listing_items(payload)]


def _request_json(url: str, api_key: str, api_mode: str, timeout: float) -> Any:
    headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    if api_key:
        if api_mode == "anthropic_messages":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _probe_urls(base_url: str, models_url: str) -> list[str]:
    if models_url:
        return [models_url]
    base = base_url.rstrip("/")
    if not base:
        return []
    candidates = [base + "/models"]
    if base.endswith("/v1"):
        candidates.append(base[: -len("/v1")] + "/models")
    else:
        candidates.append(base + "/v1/models")
    seen: list[str] = []
    for url in candidates:
        if url not in seen:
            seen.append(url)
    return seen


def _generic_fetch(base_url: str, models_url: str, api_key: str, api_mode: str, timeout: float) -> tuple[list[dict[str, Any]], str]:
    """GET {base_url}/models (or models_url), with the same /v1 fallback Hermes uses."""
    last_error = ""
    for url in _probe_urls(base_url, models_url):
        try:
            payload = _request_json(url, api_key, api_mode, timeout)
            items = _parse_listing_items(payload)
            # Anthropic-style pagination: continue while has_more and a last_id cursor is given.
            seen_cursors: set[str] = set()
            seen_ids = {item["id"] for item in items}
            cursor = payload.get("last_id") if isinstance(payload, dict) else None
            pages = 0
            while (isinstance(payload, dict) and payload.get("has_more") and isinstance(cursor, str)
                   and cursor and cursor not in seen_cursors and pages < 20):
                seen_cursors.add(cursor)
                pages += 1
                sep = "&" if "?" in url else "?"
                payload = _request_json(f"{url}{sep}after_id={urllib.parse.quote(cursor)}", api_key, api_mode, timeout)
                for extra in _parse_listing_items(payload):
                    if extra["id"] not in seen_ids:
                        seen_ids.add(extra["id"])
                        items.append(extra)
                cursor = payload.get("last_id") if isinstance(payload, dict) else None
            if items:
                return items, url
            last_error = f"{url} returned no model ids"
        except Exception as exc:  # health: allow BLE001 -- one candidate failing must not hide the next
            last_error = f"{url}: {type(exc).__name__}: {exc}"
    return [], last_error


def _profile_fetch(profile, base_url: Optional[str], api_key: str, timeout: float) -> list[str]:
    """Use Hermes' own provider catalog call when the profile defines one or needs no api_key."""
    try:
        from providers.base import ProviderProfile  # type: ignore

        own_fetch = type(profile).fetch_models is not ProviderProfile.fetch_models
        auth_type = str(getattr(profile, "auth_type", "") or "")
        if not own_fetch and auth_type == "api_key" and not api_key:
            return []
        models = profile.fetch_models(api_key=api_key or None, base_url=(base_url or None), timeout=timeout)
        if not models:
            return []
        return [str(m).strip() for m in models if isinstance(m, (str, int, float)) and str(m).strip()]
    except Exception:  # health: allow BLE001 -- a provider's own fetch failure falls through to /models
        return []


def _fetch_live(route: dict[str, Any], timeout: float) -> tuple[list[dict[str, Any]], str, str]:
    """Return ``(items, source, error)`` from the provider's own listing API."""
    base_url = route["base_url"]
    api_key = route["api_key"]
    api_mode = route["api_mode"]
    profile = route["profile"]
    models_url = str(getattr(profile, "models_url", "") or "").strip() if profile is not None else ""
    # A caller-supplied base_url is a custom/relay endpoint: its own /models decides, not models_url.
    caller_base = str(route.get("caller_base_url") or "").strip()
    if caller_base and caller_base.rstrip("/") != str(getattr(profile, "base_url", "") or "").strip().rstrip("/"):
        models_url = ""

    if profile is not None:
        # A profile's own fetch may be a different protocol (Anthropic pagination, Codex): use it
        # first. The inherited /models fetch is skipped because the generic fetch below reads the
        # same endpoint and keeps each item's metadata, which a bare id list would throw away.
        own_fetch = False
        try:
            from providers.base import ProviderProfile  # type: ignore
            own_fetch = type(profile).fetch_models is not ProviderProfile.fetch_models
        except Exception:  # health: allow BLE001 -- providers.base absent; use the generic /models fetch
            own_fetch = False
        if own_fetch:
            ids = _profile_fetch(profile, base_url or None, api_key, timeout)
            if ids:
                return [{"id": m} for m in ids], "provider-profile", ""
        # Hermes never probes a key-gated provider without a credential; matching that keeps a
        # picker open from stalling on providers the profile says need an API key.
        if (str(getattr(profile, "auth_type", "") or "") == "api_key" and not api_key
                and not str(route.get("caller_base_url") or "").strip()):
            return [], "", "no credential resolved for this provider; set its API key or pass base_url"
    items, last_error = _generic_fetch(base_url, models_url, api_key, api_mode, timeout)
    if items:
        return items, "models-api", ""
    if not base_url:
        return [], "", "no base_url resolved for this provider; pass base_url or configure the provider"
    return [], "", last_error or "no model listing returned"


def _metadata_count(items: list[dict[str, Any]]) -> int:
    return sum(1 for item in items if item_metadata(item))


def _listing_result(
    *,
    name: str,
    base_url: str,
    models: list[str],
    items: list[dict[str, Any]],
    cached: bool,
    stale: bool,
    fetched_at: float,
    expiry: int,
    source: str,
    warnings: list[str],
    include_items: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "provider": name,
        "base_url": base_url,
        "models": models,
        "count": len(models),
        "metadata_count": _metadata_count(items),
        "cached": cached,
        "stale": stale,
        "fetched_at": _iso(fetched_at),
        "expires_at": _iso(fetched_at + expiry),
        "ttl_hours": TTL_HOURS,
        "source": source,
        "warnings": warnings,
    }
    if include_items:
        result["items"] = items
        result["selectable_models"] = selectable_models(items)
    return result


def live_catalog(
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    *,
    force: bool = False,
    ttl_seconds: int = TTL_SECONDS,
    timeout: float = 8.0,
    now: Optional[float] = None,
    include_items: bool = False,
) -> dict[str, Any]:
    """24-hour cached live model listing for a provider (or a bare ``base_url`` endpoint).

    Served from ``$HERMES_HOME/models-metadata/live-models/`` while younger than
    ``ttl_seconds`` (24h default) unless ``force``. Each item's own metadata members
    (context window, modality, capabilities) are kept alongside its id in the cache.
    Never raises.
    """
    warnings: list[str] = []
    current = time.time() if now is None else float(now)
    try:
        normalized = _normalize(provider)
        route = _resolve_route(normalized, base_url)
        route["caller_base_url"] = base_url or ""
        effective = route["base_url"] or str(base_url or "").strip().rstrip("/")
        route["base_url"] = effective
        if not normalized and not effective:
            return {"provider": "", "base_url": "", "models": [], "count": 0, "metadata_count": 0,
                    "cached": False, "stale": False, "fetched_at": "", "expires_at": "",
                    "ttl_hours": TTL_HOURS, "source": "",
                    "warnings": ["pass provider or base_url to list models"]}
        name = normalized or urllib.parse.urlparse(effective).hostname or "endpoint"
        route["provider"] = name
        path = _cache_path(name, effective, route["api_mode"], route["api_key"])
        cached = _read_cache(path)
        expiry = TTL_SECONDS if ttl_seconds is None else int(ttl_seconds)
        fresh = bool(
            cached is not None
            and not force
            and current - float(cached["fetched_at"]) < expiry
        )
        if fresh:
            return _listing_result(
                name=name, base_url=cached.get("base_url", effective),
                models=cached["models"], items=cached["items"],
                cached=True, stale=False, fetched_at=float(cached["fetched_at"]),
                expiry=expiry, source=cached.get("source", ""), warnings=warnings,
                include_items=include_items)
        items, source, error = _fetch_live(route, timeout)
        if items:
            models = [item["id"] for item in items]
            entry = {
                "provider": name,
                "base_url": effective,
                "api_mode": route["api_mode"],
                "fetched_at": current,
                "models": models,
                "items": items,
                "source": source,
            }
            _write_cache(path, entry)
            return _listing_result(
                name=name, base_url=effective, models=models, items=items,
                cached=False, stale=False, fetched_at=current, expiry=expiry,
                source=source, warnings=warnings, include_items=include_items)
        if error:
            warnings.append(f"live model listing failed: {error}")
        if cached is not None and cached.get("models") and not force:
            warnings.append(
                f"serving stale cache from {_iso(cached['fetched_at'])} (24h TTL expired at "
                f"{_iso(float(cached['fetched_at']) + expiry)})")
            return _listing_result(
                name=name, base_url=cached.get("base_url", effective),
                models=cached["models"], items=cached["items"],
                cached=True, stale=True, fetched_at=float(cached["fetched_at"]),
                expiry=expiry, source=cached.get("source", ""), warnings=warnings,
                include_items=include_items)
        return _listing_result(
            name=name, base_url=effective, models=[], items=[],
            cached=False, stale=False, fetched_at=current, expiry=expiry,
            source="", warnings=warnings, include_items=include_items)
    except Exception as exc:  # health: allow BLE001 -- the listing tool never raises; it reports the failure
        warnings.append(f"live model listing stopped early: {type(exc).__name__}: {exc}")
        return {"provider": str(provider or ""), "base_url": str(base_url or ""), "models": [],
                "count": 0, "metadata_count": 0, "cached": False, "stale": False,
                "fetched_at": "", "expires_at": "", "ttl_hours": TTL_HOURS, "source": "",
                "warnings": warnings}


# -- interpreting listing metadata ------------------------------------------------------------------
def item_metadata(item: Any) -> dict[str, Any]:
    """The item's own members beyond its id and the listing envelope (context, modality, capabilities)."""
    if not isinstance(item, dict):
        return {}
    return {k: v for k, v in item.items() if k not in _ENVELOPE_KEYS}


def item_is_chat(item: Any) -> bool:
    """Whether a listing item can serve a chat turn: metadata first, then the id's name shape.

    A listing item with its own ``model_type``/``type``/``output_modalities`` is believed; one
    with none falls back to the non-chat id tokens (embeddings, rerankers, detectors, generators).
    Unknown metadata fails open (True).
    """
    if not isinstance(item, dict):
        return False
    meta = item_metadata(item)
    model_type = str(meta.get("model_type") or meta.get("type") or "").strip().lower()
    if model_type:
        if model_type in _NON_CHAT_MODEL_TYPES:
            return False
        if model_type in _CHAT_MODEL_TYPES:
            return True
    outputs = meta.get("output_modalities")
    if isinstance(outputs, list) and outputs:
        kinds = {str(kind or "").strip().lower() for kind in outputs if str(kind or "").strip()}
        if kinds & {"image", "video", "audio"} and not kinds & {"text", "chat"}:
            return False
    endpoints = meta.get("supported_endpoints")
    if isinstance(endpoints, list) and endpoints:
        chat_marks = ("/chat/completions", "/completions", "/messages", "/responses")
        if not any(isinstance(ep, str) and any(mark in ep for mark in chat_marks) for ep in endpoints):
            return False
    tags = meta.get("tags")
    if isinstance(tags, list) and any(str(t or "").strip().lower() in _GENERATION_TYPES for t in tags):
        if not any(str(t or "").strip().lower() in _CHAT_MODEL_TYPES for t in tags):
            return False
    if (meta.get("supports_tools") is True or meta.get("supports_thinking") is True
            or meta.get("supports_structured_output") is True):
        return True
    return not bool(_NON_CHAT_ID_RE.search(str(item.get("id") or "")))


def selectable_models(items_or_listing: Any) -> list[str]:
    """Chat-capable model ids from a listing result (or item list), in listing order."""
    items: Any = items_or_listing
    if isinstance(items_or_listing, dict):
        items = items_or_listing.get("items")
        if not isinstance(items, list):
            items = [{"id": m} for m in (items_or_listing.get("models") or [])]
    if not isinstance(items, list):
        return []
    return [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id") and item_is_chat(item)]


def _route_cache(provider: Optional[str], base_url: Optional[str]) -> tuple[str, str, Path]:
    normalized = _normalize(provider)
    route = _resolve_route(normalized, base_url)
    effective = route["base_url"] or str(base_url or "").strip().rstrip("/")
    name = normalized or urllib.parse.urlparse(effective).hostname or "endpoint"
    return name, effective, _cache_path(name, effective, route["api_mode"], route["api_key"])


def cached_listing(provider: Optional[str] = None, base_url: Optional[str] = None, *,
                   allow_stale: bool = True, now: Optional[float] = None) -> dict[str, Any]:
    """The route's cached listing from disk only — never opens a socket. ``{}`` when absent/expired."""
    try:
        _name, _effective, path = _route_cache(provider, base_url)
        data = _read_cache(path)
    except Exception:  # health: allow BLE001 -- cache lookup never raises; a miss is an empty listing
        return {}
    if not data:
        return {}
    current = time.time() if now is None else float(now)
    if not allow_stale and current - float(data["fetched_at"]) >= TTL_SECONDS:
        return {}
    return data


def model_metadata(model: str, provider: Optional[str] = None, base_url: Optional[str] = None, *,
                   allow_stale: bool = True) -> dict[str, Any]:
    """The cached listing item for ``model`` (its metadata), or ``{}``. Disk only, never raises."""
    wanted = str(model or "").strip().lower()
    if not wanted:
        return {}
    data = cached_listing(provider, base_url, allow_stale=allow_stale)
    for item in data.get("items") or []:
        if str(item.get("id") or "").strip().lower() == wanted:
            return dict(item)
    return {}


def _as_positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = int(value)
        return number if number > 0 else None
    text = str(value or "").strip().replace(",", "").replace("_", "")
    if text.isdigit():
        number = int(text)
        return number if number > 0 else None
    return None


def model_context_window(model: str, provider: Optional[str] = None, base_url: Optional[str] = None) -> Optional[int]:
    """The context window a listing item reports for ``model`` (its metadata), or None."""
    item = model_metadata(model, provider, base_url)
    for key in _CONTEXT_KEYS:
        value = _as_positive_int(item.get(key))
        if value:
            return value
    return None


def validate_live_model(
    model: str,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    *,
    force: bool = False,
    ttl_seconds: int = TTL_SECONDS,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Is *model* in the provider's live (24h-cached) ``/models`` listing?"""
    wanted = str(model or "").strip()
    listing = live_catalog(provider, base_url, force=force, ttl_seconds=ttl_seconds, timeout=timeout)
    models = listing["models"]
    found = False
    matched = ""
    if wanted and models:
        lowered = {m.lower(): m for m in models}
        key = wanted.lower()
        if key in lowered:
            found, matched = True, lowered[key]
        elif "/" in wanted:
            # Aggregator spelling: accept the bare id when the listing carries vendor/model.
            suffix = key.split("/", 1)[1]
            for low, original in lowered.items():
                if "/" in low and low.split("/", 1)[1] == suffix:
                    found, matched = True, original
                    break
        else:
            # Listed as vendor/<wanted> (aggregators) — accept the bare model id the caller typed.
            for low, original in lowered.items():
                if "/" in low and low.split("/", 1)[1] == key:
                    found, matched = True, original
                    break
    suggestions: list[str] = []
    if not found and models and wanted:
        suggestions = difflib.get_close_matches(wanted, models, n=5, cutoff=0.4)
    message = ""
    if found:
        message = f"`{wanted}` is listed by {listing['provider'] or listing['base_url']} (as `{matched}`)."
    elif models:
        message = f"`{wanted}` was not found in the live model listing of {listing['provider'] or listing['base_url']}."
        if suggestions:
            message += " Closest listed models: " + ", ".join(suggestions) + "."
    elif listing["warnings"]:
        message = "could not verify: " + "; ".join(listing["warnings"])
    return {
        "model": wanted,
        "provider": listing["provider"],
        "base_url": listing["base_url"],
        "found": found,
        "matched": matched,
        "suggestions": suggestions,
        "message": message,
        "count": listing["count"],
        "cached": listing["cached"],
        "stale": listing["stale"],
        "fetched_at": listing["fetched_at"],
        "expires_at": listing["expires_at"],
        "ttl_hours": listing["ttl_hours"],
        "warnings": listing["warnings"],
    }
