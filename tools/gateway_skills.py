"""Managed connector gateway skill guides (``gateway:<slug>``).

Each guide in :data:`GUIDES` is listed when the cached access token's ``flags`` claim carries its gate, so
the skills index and ``skills_list`` read config and the token only, with no network call. A grant reaches a
running session at its next token refresh, and the per-turn skills delta (``agent.skills_index_delta``)
announces it without touching the stored system prompt. Only an explicit ``skill_view`` asks the gateway,
for the guide's current Markdown (``GET /v1/skills/<slug>``), backed by a local memory + disk TTL/ETag cache.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http.cookiejar import DefaultCookiePolicy
import json
from pathlib import Path, PurePosixPath
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional
from urllib.parse import quote, urlencode

from agent.skill_utils import clip_skill_description, get_disabled_skill_names, parse_qualified_name
from hermes_cli.anon_auth import ANON_ACCOUNT_TIER, ANON_CLIENT_ID, held_connectors_token, is_guest_state
from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_constants import get_hermes_home
from tools.connectors.gateway.config import ConnectorConfig, load_config
from tools.managed_gateway_auth import (
    connector_gateway_origin,
    is_managed_nous_gateway_url,
    managed_gateway_auth_headers,
)
from tools.managed_gateway_identity import user_agent
from tools.managed_tool_gateway import _clean, _read_nous_provider_state, _read_user_token_override
from tools.skills_tool_plugin import _fail, _json
from tools.skills_tool_setup import SkillReadinessStatus
from utils import atomic_json_write, read_json_or_empty

GATEWAY_SKILL_NAMESPACE = "gateway"
GUIDE_FORMAT = 1
MAX_FILE_BYTES = 256 * 1024
MAX_FILES_PER_GUIDE = 32
LINKED_GROUPS = ("references", "examples")
REQUEST_TIMEOUT_SECONDS = 10.0
CACHE_TTL_SECONDS = 30 * 60

_VERSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class _Unavailable(RuntimeError):
    pass


class _RejectAllCookies(DefaultCookiePolicy):
    def set_ok(self, cookie: Any, request: Any) -> bool:
        return False

    def return_ok(self, cookie: Any, request: Any) -> bool:
        return False


@dataclass(frozen=True)
class GatewaySkillEntry:
    name: str
    description: str
    toolkit: str
    gate: str

    @property
    def slug(self) -> str:
        return self.name.removeprefix(f"{GATEWAY_SKILL_NAMESPACE}:")


@dataclass(frozen=True)
class _CachedGuide:
    etag: Optional[str]
    fetched_at: float
    payload: dict[str, Any]


GUIDES = (
    GatewaySkillEntry(
        name="gateway:hosted-artifacts",
        description="Use when publishing, reading or updating Hosted Artifacts.",
        toolkit="artifacts",
        gate="hosted-artifacts",
    ),
    GatewaySkillEntry(
        name="gateway:hermes-mail",
        description="Use for Hermes Mail claim, inbox, drafts and calendar.",
        toolkit="hermes_mail",
        gate="hermes-mail",
    ),
    GatewaySkillEntry(
        name="gateway:triggers",
        description="Use when the user wants to hear about things in their apps.",
        toolkit="triggers",
        gate="connector-events",
    ),
)

_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: dict[tuple[str, str, str, str], _CachedGuide] = {}
_HTTP_SESSION: Any = None
_HTTP_LOCK = threading.Lock()


def clear_gateway_skills_cache() -> None:
    """Drop in-memory cached gateway guides (tests and explicit resets)."""
    with _CACHE_LOCK:
        _MEMORY_CACHE.clear()


def _http_session() -> Any:
    global _HTTP_SESSION
    if _HTTP_SESSION is not None:
        return _HTTP_SESSION
    with _HTTP_LOCK:
        if _HTTP_SESSION is None:
            import requests  # health: allow PLC0415 -- 35 ms on every skills_tool import; only a gateway request needs it
            from requests.adapters import HTTPAdapter  # health: allow PLC0415 -- paired with lazy requests import above

            session = requests.Session()
            session.cookies.set_policy(_RejectAllCookies())
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _HTTP_SESSION = session
    return _HTTP_SESSION


def _gateway_origin(config: Optional[ConnectorConfig] = None) -> Optional[str]:
    if not (config or load_config()).enabled:
        return None
    try:
        origin = connector_gateway_origin().strip().rstrip("/")
    except ValueError:
        return None
    return origin if origin and is_managed_nous_gateway_url(f"{origin}/v1/skills") else None


def account_claims() -> dict[str, Any]:
    """The claims of the signed-in account's cached access token, from config and the auth store only: no
    network, no OAuth refresh. Empty for a guest and for nobody."""
    state = _read_nous_provider_state()
    if is_guest_state(state):
        return {}
    claims = _decode_jwt_claims(_read_user_token_override() or _clean(held_connectors_token(state)))
    guest = claims.get("client_id") == ANON_CLIENT_ID or claims.get("account_tier") == ANON_ACCOUNT_TIER
    return {} if guest else claims


def token_flags() -> frozenset[str]:
    """The features the Portal has switched on for the signed-in account, from its cached access token. Every
    surface that follows a rollout asks here (Desktop reads it as ``flags`` on ``GET /api/portal``). Guests get
    none, whatever their token carries: at general availability a guest token holds the gate too."""
    claims = account_claims()
    flags = claims.get("flags")
    if claims.get("managed_tools") is not True or not isinstance(flags, list):
        return frozenset()
    return frozenset(flag for flag in flags if isinstance(flag, str))


def _admitted(config: Optional[ConnectorConfig] = None) -> tuple[GatewaySkillEntry, ...]:
    if _gateway_origin(config) is None:
        return ()
    flags = token_flags()
    return tuple(guide for guide in GUIDES if guide.gate in flags)


def _enabled(guide: GatewaySkillEntry, disabled: set[str], config: Optional[ConnectorConfig] = None) -> bool:
    return guide.name not in disabled and guide.toolkit not in (config or load_config()).disabled_connectors


def cached_gateway_skill_rows(disabled: set[str]) -> list[tuple[str, str]]:
    """``(name, description)`` rows for the skills index."""
    config = load_config()
    return [(guide.name, clip_skill_description(guide.description))
            for guide in _admitted(config) if _enabled(guide, disabled, config)]


def list_gateway_skills() -> list[dict[str, Any]]:
    """``skills_list`` rows."""
    config = load_config()
    disabled = get_disabled_skill_names()
    return [{"name": guide.name, "description": guide.description, "category": GATEWAY_SKILL_NAMESPACE}
            for guide in _admitted(config) if _enabled(guide, disabled, config)]


def _valid_linked_path(group: str, path: object) -> bool:
    if not isinstance(path, str) or not path or len(path) > 256 or not path.lower().endswith(".md"):
        return False
    if any(ch in path for ch in "\\?#") or any(ord(ch) < 32 for ch in path):
        return False
    posix = PurePosixPath(path)
    return (posix.as_posix() == path and not posix.is_absolute() and len(posix.parts) >= 2
            and posix.parts[0] == group and not {".", ".."} & set(posix.parts))


def _parse_linked_files(raw: object) -> dict[str, list[str]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or set(raw) - set(LINKED_GROUPS):
        raise _Unavailable("gateway guide linked_files has an unknown group")
    groups: dict[str, list[str]] = {}
    for group in LINKED_GROUPS:
        paths = raw.get(group) or []
        if not isinstance(paths, list) or not all(_valid_linked_path(group, path) for path in paths):
            raise _Unavailable(f"gateway guide linked_files.{group} is invalid")
        if paths:
            groups[group] = sorted(set(paths))
    if sum(map(len, groups.values())) > MAX_FILES_PER_GUIDE:
        raise _Unavailable("gateway guide links too many files")
    return groups


def _disk_cache_path(home: Path, origin: str, slug: str, file_key: str) -> Path:
    origin_key = hashlib.sha256(origin.encode("utf-8")).hexdigest()[:16]
    doc_key = hashlib.sha256(file_key.encode("utf-8")).hexdigest()[:16]
    return home / "cache" / "gateway-skills" / origin_key / slug / f"{doc_key}.json"


def _read_cache(home: Path, origin: str, slug: str, file_key: str) -> Optional[_CachedGuide]:
    key = (str(home), origin, slug, file_key)
    with _CACHE_LOCK:
        hit = _MEMORY_CACHE.get(key)
    if hit is not None:
        return hit
    raw = read_json_or_empty(_disk_cache_path(home, origin, slug, file_key))
    payload = raw.get("payload")
    fetched_at = raw.get("fetched_at")
    etag = raw.get("etag")
    if not isinstance(payload, dict) or not isinstance(fetched_at, (int, float)):
        return None
    entry = _CachedGuide(etag=etag if isinstance(etag, str) and etag else None,
                         fetched_at=float(fetched_at), payload=payload)
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = entry
    return entry


def _write_cache(home: Path, origin: str, slug: str, file_key: str, entry: _CachedGuide) -> None:
    key = (str(home), origin, slug, file_key)
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = entry
    path = _disk_cache_path(home, origin, slug, file_key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, {"etag": entry.etag, "fetched_at": entry.fetched_at, "payload": entry.payload})
    except OSError:
        return


def _evict_cache(home: Path, origin: str, slug: str, file_key: str) -> None:
    key = (str(home), origin, slug, file_key)
    with _CACHE_LOCK:
        _MEMORY_CACHE.pop(key, None)
    try:
        _disk_cache_path(home, origin, slug, file_key).unlink(missing_ok=True)
    except OSError:
        return


def _send_get(url: str, headers: dict[str, str]) -> tuple[int, dict[str, Any], Optional[str]]:
    """``(status, JSON object, etag)``; body is read within ``MAX_FILE_BYTES`` only for 200."""
    import requests  # health: allow PLC0415 -- 35 ms on every skills_tool import; only a gateway request needs it

    session = _http_session()
    try:
        response = session.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, allow_redirects=False, stream=True)
    except (requests.RequestException, OSError) as exc:
        raise _Unavailable(f"gateway skills request failed: {exc}") from exc
    with response:
        etag = response.headers.get("ETag")
        if response.status_code != 200:
            # Drain small non-200 bodies so urllib3 returns the HTTP/1.1 socket to the keep-alive pool.
            try:
                drained = 0
                for chunk in response.iter_content(chunk_size=4096):
                    drained += len(chunk)
                    if drained >= 16384:
                        break
            except (requests.RequestException, OSError):
                pass
            return response.status_code, {}, etag
        body = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=16384):
                body.extend(chunk)
                if len(body) > MAX_FILE_BYTES:
                    raise _Unavailable("gateway skills reply exceeds its byte limit")
        except (requests.RequestException, OSError) as exc:
            raise _Unavailable(f"gateway skills reply was cut off: {exc}") from exc
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _Unavailable("gateway skills reply is not JSON") from exc
    if not isinstance(payload, dict):
        raise _Unavailable("gateway skills reply is not a JSON object")
    return 200, payload, etag


def _http_get(url: str, *, if_none_match: Optional[str] = None) -> tuple[int, dict[str, Any], Optional[str]]:
    """Public CDN-cacheable GET without ``Authorization``; retries once with bearer only if an older gateway returns 401."""
    headers = {"Accept": "application/json", "User-Agent": user_agent()}
    if if_none_match:
        headers["If-None-Match"] = if_none_match
    status, payload, etag = _send_get(url, headers)
    if status == 401:
        auth_headers = managed_gateway_auth_headers(url)
        if not str(auth_headers.get("Authorization", "")).startswith("Bearer "):
            raise _Unavailable("no managed gateway bearer available")
        return _send_get(url, {**headers, **auth_headers})
    return status, payload, etag


def _guide_reply(guide: GatewaySkillEntry, file_path: Optional[str], payload: dict[str, Any]) -> str:
    content, version = payload.get("content"), payload.get("version")
    if (type(payload.get("format")) is not int or payload["format"] != GUIDE_FORMAT or payload.get("name") != guide.name
            or (file_path is not None and payload.get("file") != file_path)):
        raise _Unavailable("gateway guide reply does not match the request")
    if not isinstance(content, str):
        raise _Unavailable("gateway guide reply has no content")
    version = version if isinstance(version, str) and _VERSION_RE.fullmatch(version) else None
    if file_path is not None:
        return _json({"success": True, "name": guide.name, "version": version, "file": file_path,
                      "content": content, "file_type": PurePosixPath(file_path).suffix})
    linked = _parse_linked_files(payload.get("linked_files"))
    example = next((path for paths in linked.values() for path in paths), None)
    return _json({
        "success": True, "name": guide.name, "description": guide.description, "version": version,
        "content": content, "linked_files": linked or None,
        "usage_hint": (f"To view linked files, call skill_view(name, file_path) where file_path is e.g. '{example}'"
                       if example else None),
        "readiness_status": SkillReadinessStatus.AVAILABLE.value,
    })


def resolve_gateway_skill_view(
    name: str,
    file_path: Optional[str] = None,
    *,
    now: Callable[[], float] = time.time,
) -> Optional[str]:
    """``skill_view`` answer for an admitted ``gateway:<slug>`` guide, or None when no admitted guide has that
    name (a local skill in a ``gateway`` category or a plugin skill then resolves as usual)."""
    namespace, slug = parse_qualified_name(name)
    config = load_config()
    if namespace != GATEWAY_SKILL_NAMESPACE or (origin := _gateway_origin(config)) is None:
        return None
    guide = next((guide for guide in _admitted(config) if guide.slug == slug), None)
    if guide is None:
        return None
    if not _enabled(guide, get_disabled_skill_names(), config):
        return _fail(f"Skill '{guide.name}' is disabled.")
    if file_path is not None and not any(_valid_linked_path(group, file_path) for group in LINKED_GROUPS):
        return _fail(f"Invalid file path '{file_path}'. Gateway guides link only Markdown files under "
                     "'references/' or 'examples/'.")
    home = get_hermes_home()
    file_key = file_path or ""
    cached = _read_cache(home, origin, guide.slug, file_key)
    cached_reply: Optional[str] = None
    if cached is not None:
        try:
            cached_reply = _guide_reply(guide, file_path, cached.payload)
        except _Unavailable:
            _evict_cache(home, origin, guide.slug, file_key)
            cached = None
    checked_at = now()
    if cached is not None and cached_reply is not None and 0 <= checked_at - cached.fetched_at < CACHE_TTL_SECONDS:
        return cached_reply

    query = f"?{urlencode({'file': file_path})}" if file_path is not None else ""
    url = f"{origin}/v1/skills/{quote(guide.slug, safe='')}{query}"
    try:
        status, payload, etag = _http_get(url, if_none_match=cached.etag if cached is not None else None)
        if status == 304 and cached is not None and cached_reply is not None:
            _write_cache(home, origin, guide.slug, file_key,
                         _CachedGuide(etag=etag or cached.etag, fetched_at=checked_at, payload=cached.payload))
            return cached_reply
        if status in (401, 403):
            _evict_cache(home, origin, guide.slug, file_key)
            return _fail(f"Access to gateway skill '{guide.name}' was refused.")
        if status in (404, 410):
            _evict_cache(home, origin, guide.slug, file_key)
            if file_path is not None:
                return _fail(
                    f"File '{file_path}' not found in skill '{guide.name}' (or the guide is no longer available).",
                    hint=f"Call skill_view('{guide.name}') to check availability and list its linked files.",
                )
            return _fail(f"Gateway skill '{guide.name}' is no longer available.")
        if status != 200:
            raise _Unavailable(f"gateway skills answered HTTP {status}")
        reply = _guide_reply(guide, file_path, payload)
        _write_cache(home, origin, guide.slug, file_key, _CachedGuide(etag=etag, fetched_at=checked_at, payload=payload))
        return reply
    except _Unavailable as exc:
        if cached_reply is not None:
            return cached_reply
        return _fail(f"Gateway skill '{guide.name}' could not be loaded right now: {exc}")
