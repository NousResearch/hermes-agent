"""Client for the managed connector gateway's skill guides (``GET /v1/skills``).

The gateway decides which Markdown guides an account may see. This module caches its answer per profile,
origin, account and org, so the skills index lists ``gateway:<slug>`` rows with no network call. A session
revalidates the cache at turn start once it is due, and the per-turn skills delta
(``agent.skills_index_delta``) tells the model what changed without touching the stored system prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import logging
import math
from pathlib import Path, PurePosixPath
import re
import threading
import time
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import quote, urlencode

from agent.memory_provider import spawn_context_thread
from agent.skill_utils import clip_skill_description, get_disabled_skill_names, parse_qualified_name
from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_constants import get_hermes_home
from tools.connectors.gateway.config import load_config
from tools.managed_gateway_auth import (
    connector_gateway_origin,
    is_managed_nous_gateway_url,
    managed_gateway_auth_headers,
)
from tools.managed_tool_gateway import peek_nous_access_token
from tools.skills_tool_plugin import MAX_DESCRIPTION_LENGTH, _fail, _json, _truncate_description
from tools.skills_tool_setup import SkillReadinessStatus
from utils import atomic_json_write

logger = logging.getLogger(__name__)

GATEWAY_SKILL_NAMESPACE = "gateway"
CATALOG_FORMAT = 1
MAX_CATALOG_BYTES = 64 * 1024
MAX_FILE_BYTES = 256 * 1024
MAX_FILES_PER_GUIDE = 32
LINKED_GROUPS = ("references", "examples")
REQUEST_TIMEOUT_SECONDS = 10.0
TURN_START_TIMEOUT_SECONDS = 5.0
LISTED_RETRY_SECONDS = 210.0
EMPTY_RETRY_SECONDS = 30.0
LAST_ANSWER_MAX_AGE_SECONDS = 300.0

_SESSION_SKILL_TOOLS = frozenset({"skills_list", "skill_view", "skill_manage"})
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VERSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_TOOLKIT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_LOCK = threading.Lock()
_CATALOGS: dict[str, GatewaySkillCatalog] = {}
_PARTITION_LOCKS: dict[str, threading.Lock] = {}
_STORES: dict[str, int] = {}


class _GatewayError(RuntimeError):
    pass


class _Refused(_GatewayError):
    pass


class _Absent(_GatewayError):
    pass


class _Unreachable(_GatewayError):
    pass


@dataclass(frozen=True)
class GatewayScope:
    origin: str
    key: str
    catalog_path: Path


@dataclass(frozen=True)
class GatewaySkillEntry:
    name: str
    slug: str
    description: str
    version: str
    toolkit: Optional[str] = None


@dataclass(frozen=True)
class GatewaySkillCatalog:
    """The gateway's last answer for one partition: ``fetched_at`` is when it answered, ``checked_at``
    when it was last asked. Through failed checks the rows stay listed until ``LAST_ANSWER_MAX_AGE_SECONDS``
    past the answer, because every tool call is checked live and hiding them at once would announce a
    removal and an addition around each brief outage."""

    skills: tuple[GatewaySkillEntry, ...]
    etag: Optional[str]
    fetched_at: float
    checked_at: float
    retry_seconds: float

    def due(self, now: float) -> bool:
        return now < self.checked_at or now - self.checked_at >= self.retry_seconds

    def listed(self, now: float) -> tuple[GatewaySkillEntry, ...]:
        return self.skills if now - self.fetched_at <= LAST_ANSWER_MAX_AGE_SECONDS else ()

    def by_slug(self, slug: str) -> Optional[GatewaySkillEntry]:
        return next((entry for entry in self.skills if entry.slug == slug), None)


def _answered(skills: tuple[GatewaySkillEntry, ...], etag: Optional[str], now: float) -> GatewaySkillCatalog:
    """An answer from the gateway. An empty catalog is how it answers an account it does not admit yet,
    so it is asked again soon: a grant must reach a running session within minutes."""
    return GatewaySkillCatalog(skills, etag, now, now, LISTED_RETRY_SECONDS if skills else EMPTY_RETRY_SECONDS)


def _unanswered(previous: Optional[GatewaySkillCatalog], now: float) -> GatewaySkillCatalog:
    if previous is None:
        return GatewaySkillCatalog((), None, 0.0, now, EMPTY_RETRY_SECONDS)
    return replace(previous, checked_at=now, retry_seconds=EMPTY_RETRY_SECONDS)


def clear_gateway_skills_memory_cache() -> None:
    with _LOCK:
        _CATALOGS.clear()


def _hash(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:32]


def _resolve_scope() -> Optional[GatewayScope]:
    """The active partition, from config and the cached token only: no network, no OAuth refresh."""
    if not load_config().enabled:
        return None
    try:
        origin = connector_gateway_origin().strip().rstrip("/")
    except ValueError:
        return None
    if not origin or not is_managed_nous_gateway_url(f"{origin}/v1/skills"):
        return None
    token = peek_nous_access_token()
    if not token:
        return None
    claims = _decode_jwt_claims(token) or {}
    sub, org = claims.get("sub"), claims.get("org_id") or claims.get("organisation_id")
    account = f"sub:{sub}" if isinstance(sub, str) and sub else f"token:{_hash(token)}"
    org_part = f"org:{org}" if isinstance(org, str) and org else "org:none"
    home = get_hermes_home().resolve()
    key = _hash(str(home), origin, account, org_part)
    return GatewayScope(origin=origin, key=key, catalog_path=home / "cache" / "gateway_skills" / key / "catalog.json")


def _valid_linked_path(group: str, path: object) -> bool:
    if not isinstance(path, str) or not path or len(path) > 256 or not path.lower().endswith(".md"):
        return False
    if any(ch in path for ch in "\\?#") or any(ord(ch) < 32 for ch in path):
        return False
    posix = PurePosixPath(path)
    return (posix.as_posix() == path and not posix.is_absolute() and len(posix.parts) >= 2
            and posix.parts[0] == group and not {".", ".."} & set(posix.parts))


def _index_safe(text: str) -> str:
    """One line with no angle brackets: a row of the ``<available_skills>`` block must stay one row."""
    return " ".join(text.translate({ord("<"): " ", ord(">"): " "}).split())


def _parse_entry(raw: object) -> Optional[GatewaySkillEntry]:
    if not isinstance(raw, Mapping):
        return None
    name, description, version, toolkit = (raw.get(k) for k in ("name", "description", "version", "toolkit"))
    prefix = f"{GATEWAY_SKILL_NAMESPACE}:"
    if not isinstance(name, str) or not name.startswith(prefix) or not _SLUG_RE.fullmatch(name[len(prefix):]):
        return None
    if not isinstance(description, str) or not _index_safe(description):
        return None
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version) or ".." in version:
        return None
    if toolkit is not None and not (isinstance(toolkit, str) and _TOOLKIT_RE.fullmatch(toolkit)):
        return None
    return GatewaySkillEntry(name=name, slug=name[len(prefix):], version=version, toolkit=toolkit,
                             description=_truncate_description(_index_safe(description))[:MAX_DESCRIPTION_LENGTH])


def _parse_catalog(payload: Mapping[str, Any]) -> tuple[GatewaySkillEntry, ...]:
    if type(payload.get("format")) is not int or payload["format"] != CATALOG_FORMAT:
        raise _Unreachable("unsupported gateway skills catalog format")
    rows = payload.get("skills")
    if not isinstance(rows, list):
        raise _Unreachable("gateway skills catalog has no skills list")
    entries = [entry for entry in map(_parse_entry, rows) if entry is not None]
    if len({entry.name for entry in entries}) != len(entries):
        raise _Unreachable("gateway skills catalog repeats a name")
    return tuple(sorted(entries, key=lambda entry: entry.name))


def _parse_linked_files(raw: object) -> dict[str, list[str]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or set(raw) - set(LINKED_GROUPS):
        raise _Unreachable("gateway guide linked_files has an unknown group")
    groups: dict[str, list[str]] = {}
    for group in LINKED_GROUPS:
        paths = raw.get(group) or []
        if not isinstance(paths, list) or not all(_valid_linked_path(group, path) for path in paths):
            raise _Unreachable(f"gateway guide linked_files.{group} is invalid")
        if paths:
            groups[group] = sorted(set(paths))
    if sum(map(len, groups.values())) > MAX_FILES_PER_GUIDE:
        raise _Unreachable("gateway guide links too many files")
    return groups


def _checked_body(payload: Mapping[str, Any], entry: GatewaySkillEntry, file_path: Optional[str]) -> str:
    expected = {"format": CATALOG_FORMAT, "name": entry.name, "version": entry.version}
    if file_path is not None:
        expected["file"] = file_path
    if any(payload.get(key) != value for key, value in expected.items()) or type(payload.get("format")) is not int:
        raise _Unreachable("gateway guide reply does not match the request")
    content = payload.get("content")
    if not isinstance(content, str):
        raise _Unreachable("gateway guide reply has no content")
    return content


def _http_get(url: str, *, max_bytes: int, timeout: float, etag: Optional[str] = None) -> tuple[int, Optional[str], dict]:
    import requests  # health: allow PLC0415 -- 35 ms on every skills_tool import; only a gateway request needs it

    headers = {"Accept": "application/json", **managed_gateway_auth_headers(url)}
    if not str(headers.get("Authorization", "")).startswith("Bearer "):
        raise _Unreachable("no managed gateway bearer available")
    if etag:
        headers["If-None-Match"] = etag
    try:
        response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=False, stream=True)
    except (requests.RequestException, OSError) as exc:
        raise _Unreachable(f"gateway skills request failed: {exc}") from exc
    with response:
        status = response.status_code
        reply_etag = (response.headers.get("ETag") or "").strip() or None
        if status == 304 and etag:
            return 304, reply_etag or etag, {}
        if status in (401, 403):
            raise _Refused(f"gateway skills access refused (HTTP {status})")
        if status in (404, 410):
            raise _Absent(f"gateway skill resource not found (HTTP {status})")
        if status != 200:
            raise _Unreachable(f"gateway skills answered HTTP {status}")
        body = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=16384):
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise _Unreachable("gateway skills reply exceeds its byte limit")
        except (requests.RequestException, OSError) as exc:
            raise _Unreachable(f"gateway skills reply was cut off: {exc}") from exc
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _Unreachable("gateway skills reply is not JSON") from exc
    if not isinstance(payload, dict):
        raise _Unreachable("gateway skills reply is not a JSON object")
    return 200, reply_etag, payload


def _entry_to_json(entry: GatewaySkillEntry) -> dict[str, Any]:
    row = {"name": entry.name, "description": entry.description, "version": entry.version}
    return {**row, "toolkit": entry.toolkit} if entry.toolkit else row


def _load_catalog(scope: GatewayScope) -> Optional[GatewaySkillCatalog]:
    with _LOCK:
        if (cached := _CATALOGS.get(scope.key)) is not None:
            return cached
    try:
        raw = json.loads(scope.catalog_path.read_text(encoding="utf-8-sig"))
        times = [float(raw[key]) for key in ("fetched_at", "checked_at", "retry_seconds")]
        if not all(map(math.isfinite, times)):
            return None
        catalog = GatewaySkillCatalog(
            _parse_catalog(raw), raw.get("etag") if isinstance(raw.get("etag"), str) else None, *times)
    except (OSError, ValueError, KeyError, TypeError, _GatewayError):
        return None
    with _LOCK:
        return _CATALOGS.setdefault(scope.key, catalog)


def _store_catalog(scope: GatewayScope, catalog: GatewaySkillCatalog) -> GatewaySkillCatalog:
    with _LOCK:
        _CATALOGS[scope.key] = catalog
        _STORES[scope.key] = _STORES.get(scope.key, 0) + 1
    try:
        scope.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(scope.catalog_path, {
            "format": CATALOG_FORMAT, "etag": catalog.etag, "fetched_at": catalog.fetched_at,
            "checked_at": catalog.checked_at, "retry_seconds": catalog.retry_seconds,
            "skills": [_entry_to_json(entry) for entry in catalog.skills],
        }, mode=0o600)
    except OSError:
        logger.debug("Could not persist the gateway skills catalog", exc_info=True)
    return catalog


def _partition_lock(scope: GatewayScope) -> threading.Lock:
    with _LOCK:
        return _PARTITION_LOCKS.setdefault(scope.key, threading.Lock())


def _record_refusal(scope: GatewayScope) -> None:
    """Under the partition lock, so a check already in flight cannot store its older answer over it."""
    with _partition_lock(scope):
        _store_catalog(scope, _answered((), None, time.time()))


def _check_catalog(scope: GatewayScope, previous: Optional[GatewaySkillCatalog], timeout: float) -> GatewaySkillCatalog:
    """Ask the gateway once and record the answer. An empty catalog is asked without its ETag, so a grant
    shows even if the gateway's ETag ignores eligibility."""
    now = time.time()
    try:
        status, etag, body = _http_get(f"{scope.origin}/v1/skills", max_bytes=MAX_CATALOG_BYTES, timeout=timeout,
                                       etag=previous.etag if previous and previous.skills else None)
    except _Refused:
        return _store_catalog(scope, _answered((), None, now))
    except _Absent:
        return _store_catalog(scope, replace(_answered((), None, now), retry_seconds=LISTED_RETRY_SECONDS))
    except _GatewayError as exc:
        logger.debug("Gateway skills check failed: %s", exc)
        return _store_catalog(scope, _unanswered(previous, now))
    if status == 304 and previous is not None:
        return _store_catalog(scope, _answered(previous.skills, etag, now))
    try:
        return _store_catalog(scope, _answered(_parse_catalog(body), etag, now))
    except _GatewayError as exc:
        logger.debug("Gateway skills catalog rejected: %s", exc)
        return _store_catalog(scope, _unanswered(previous, now))


def _current_catalog(scope: GatewayScope, *, force: bool, timeout: float) -> GatewaySkillCatalog:
    """The partition's catalog, asked again when due or ``force``. Callers that wait on one partition
    share one request: a waiter returns the answer that was stored while it waited."""
    previous = _load_catalog(scope)
    if previous is not None and not force and not previous.due(time.time()):
        return previous
    with _LOCK:
        stores_seen = _STORES.get(scope.key, 0)
    with _partition_lock(scope):
        latest = _load_catalog(scope)
        with _LOCK:
            answered_while_waiting = _STORES.get(scope.key, 0) != stores_seen
        if latest is not None and answered_while_waiting:
            return latest
        return _check_catalog(scope, latest, timeout)


def _check_in_background(scope: GatewayScope) -> None:
    try:
        _current_catalog(scope, force=False, timeout=REQUEST_TIMEOUT_SECONDS)
    except Exception:
        logger.debug("Gateway skills turn-start check failed", exc_info=True)


def refresh_gateway_skills_for_turn(tool_names: Iterable[str]) -> None:
    """Turn-start revalidation for a session whose ``tool_names`` can load skills and reach the connector
    bridge. The turn waits at most ``TURN_START_TIMEOUT_SECONDS`` (a token refresh can run first); a later
    answer is stored for the next turn. Never raises into the turn."""
    names = set(tool_names or ())
    if "manage_connections" not in names or not names & _SESSION_SKILL_TOOLS:
        return
    try:
        if (scope := _resolve_scope()) is None:
            return
        previous = _load_catalog(scope)
        if previous is not None and not previous.due(time.time()):
            return
        worker = spawn_context_thread(_check_in_background, args=(scope,), name="gateway-skills-check")
        worker.start()
        worker.join(TURN_START_TIMEOUT_SECONDS)
    except Exception:
        logger.debug("Gateway skills turn-start refresh failed", exc_info=True)


def _visible(entries: Iterable[GatewaySkillEntry], disabled: set[str]) -> list[GatewaySkillEntry]:
    off = load_config().disabled_connectors
    return [entry for entry in entries if entry.name not in disabled and (entry.toolkit or "") not in off]


def cached_gateway_skill_rows(disabled: set[str]) -> list[tuple[str, str]]:
    """``(name, description)`` rows for the skills index, from the cache only (no network)."""
    scope = _resolve_scope()
    catalog = _load_catalog(scope) if scope is not None else None
    if catalog is None:
        return []
    return [(entry.name, clip_skill_description(entry.description))
            for entry in _visible(catalog.listed(time.time()), disabled)]


def list_gateway_skills() -> list[dict[str, Any]]:
    """``skills_list`` rows, after revalidating the catalog when it is due."""
    scope = _resolve_scope()
    if scope is None:
        return []
    catalog = _current_catalog(scope, force=False, timeout=REQUEST_TIMEOUT_SECONDS)
    return [{"name": entry.name, "description": entry.description, "category": GATEWAY_SKILL_NAMESPACE}
            for entry in _visible(catalog.listed(time.time()), get_disabled_skill_names())]


def _guide_url(scope: GatewayScope, entry: GatewaySkillEntry, file_path: Optional[str]) -> str:
    query = {"version": entry.version, **({"file": file_path} if file_path is not None else {})}
    return f"{scope.origin}/v1/skills/{quote(entry.slug, safe='')}?{urlencode(query)}"


def _fetch_guide(scope: GatewayScope, entry: GatewaySkillEntry, file_path: Optional[str]) -> tuple[str, dict]:
    _, _, body = _http_get(_guide_url(scope, entry, file_path), max_bytes=MAX_FILE_BYTES,
                           timeout=REQUEST_TIMEOUT_SECONDS)
    content = _checked_body(body, entry, file_path)
    return content, (_parse_linked_files(body.get("linked_files")) if file_path is None else {})


def _guide_reply(entry: GatewaySkillEntry, file_path: Optional[str], content: str, linked: dict) -> str:
    if file_path is not None:
        return _json({"success": True, "name": entry.name, "version": entry.version, "file": file_path,
                      "content": content, "file_type": PurePosixPath(file_path).suffix})
    example = next((path for paths in linked.values() for path in paths), None)
    return _json({
        "success": True, "name": entry.name, "description": entry.description, "version": entry.version,
        "content": content, "linked_files": linked or None,
        "usage_hint": (f"To view linked files, call skill_view(name, file_path) where file_path is e.g. '{example}'"
                       if example else None),
        "readiness_status": SkillReadinessStatus.AVAILABLE.value,
    })


def _missing_file_reply(scope: GatewayScope, entry: GatewaySkillEntry, file_path: str) -> str:
    try:
        _, linked = _fetch_guide(scope, entry, None)
    except _GatewayError:
        linked = {}
    return _fail(f"File '{file_path}' not found in skill '{entry.name}'.", available_files=linked or None,
                 hint="Use one of the available file paths listed above")


def _entry_refusal(entry: GatewaySkillEntry, catalog: GatewaySkillCatalog) -> Optional[str]:
    """Why ``entry`` cannot be served now, or None. The first read and the retry after a moved version
    both pass through it."""
    if entry not in catalog.listed(time.time()):
        return _fail(f"Gateway skill '{entry.name}' could not be loaded: the gateway is unreachable. Retry shortly.")
    if not _visible((entry,), get_disabled_skill_names()):
        return _fail(f"Skill '{entry.name}' is disabled.")
    return None


def _serve(scope: GatewayScope, entry: GatewaySkillEntry, file_path: Optional[str], *, retry: bool = True) -> str:
    """A 404 or 410 means the catalog's version moved: the catalog is asked once more and the read is
    retried once against the new version."""
    try:
        return _guide_reply(entry, file_path, *_fetch_guide(scope, entry, file_path))
    except _Absent:
        catalog = _current_catalog(scope, force=True, timeout=REQUEST_TIMEOUT_SECONDS)
        refreshed = catalog.by_slug(entry.slug)
        if retry and refreshed is not None and refreshed.version != entry.version:
            return _entry_refusal(refreshed, catalog) or _serve(scope, refreshed, file_path, retry=False)
        if refreshed is not None and file_path is not None:
            return _missing_file_reply(scope, entry, file_path)
        return _fail(f"Gateway skill '{entry.name}' is no longer available.")


def resolve_gateway_skill_view(name: str, file_path: Optional[str] = None) -> Optional[str]:
    """``skill_view`` answer for a managed ``gateway:<slug>`` guide, or None when the gateway does not
    manage that name (a local skill in a ``gateway`` category or a plugin skill then resolves as usual)."""
    namespace, slug = parse_qualified_name(name)
    if namespace != GATEWAY_SKILL_NAMESPACE or not _SLUG_RE.fullmatch(slug) or (scope := _resolve_scope()) is None:
        return None
    catalog = _current_catalog(scope, force=False, timeout=REQUEST_TIMEOUT_SECONDS)
    if (entry := catalog.by_slug(slug)) is None:
        return None
    if refusal := _entry_refusal(entry, catalog):
        return refusal
    if file_path is not None and not any(_valid_linked_path(group, file_path) for group in LINKED_GROUPS):
        return _fail(f"Invalid file path '{file_path}'. Gateway guides link only Markdown files under "
                     "'references/' or 'examples/'.")
    try:
        return _serve(scope, entry, file_path)
    except _Refused:
        _record_refusal(scope)
        return _fail(f"Access to gateway skill '{name}' was refused.")
    except _GatewayError as exc:
        return _fail(f"Gateway skill '{name}' could not be loaded right now: {exc}")
