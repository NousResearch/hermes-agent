"""Managed connector gateway skill guides (``gateway:<slug>``).

Each guide in :data:`GUIDES` is listed when the cached access token's ``flags`` claim carries its gate, so
the skills index and ``skills_list`` read config and the token only, with no network call. A grant reaches a
running session at its next token refresh, and the per-turn skills delta (``agent.skills_index_delta``)
announces it without touching the stored system prompt. Only an explicit ``skill_view`` asks the gateway,
for the guide's current Markdown (``GET /v1/skills/<slug>``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re
from typing import Any, Mapping, Optional
from urllib.parse import quote, urlencode

from agent.skill_utils import clip_skill_description, get_disabled_skill_names, parse_qualified_name
from hermes_cli.anon_auth import ANON_ACCOUNT_TIER, ANON_CLIENT_ID, is_guest_state
from hermes_cli.auth_constants import _decode_jwt_claims
from tools.connectors.gateway.config import load_config
from tools.managed_gateway_auth import (
    connector_gateway_origin,
    is_managed_nous_gateway_url,
    managed_gateway_auth_headers,
)
from tools.managed_tool_gateway import _read_nous_provider_state, peek_nous_access_token
from tools.skills_tool_plugin import _fail, _json
from tools.skills_tool_setup import SkillReadinessStatus

GATEWAY_SKILL_NAMESPACE = "gateway"
GUIDE_FORMAT = 1
MAX_FILE_BYTES = 256 * 1024
MAX_FILES_PER_GUIDE = 32
LINKED_GROUPS = ("references", "examples")
REQUEST_TIMEOUT_SECONDS = 10.0

_VERSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class _Unavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class GatewaySkillEntry:
    name: str
    description: str
    toolkit: str
    gate: str

    @property
    def slug(self) -> str:
        return self.name.removeprefix(f"{GATEWAY_SKILL_NAMESPACE}:")


GUIDES = (GatewaySkillEntry(
    name="gateway:hosted-artifacts", description="Use when publishing, reading or updating Hosted Artifacts.",
    toolkit="artifacts", gate="hosted-artifacts"),)


def _gateway_origin() -> Optional[str]:
    if not load_config().enabled:
        return None
    try:
        origin = connector_gateway_origin().strip().rstrip("/")
    except ValueError:
        return None
    return origin if origin and is_managed_nous_gateway_url(f"{origin}/v1/skills") else None


def _token_flags() -> frozenset[str]:
    """Gates on the cached access token, from config and the auth store only: no network, no OAuth refresh.
    Guests get none, whatever their token carries: at general availability a guest token holds the gate too."""
    token = peek_nous_access_token()
    if not token or is_guest_state(_read_nous_provider_state()):
        return frozenset()
    claims = _decode_jwt_claims(token) or {}
    flags = claims.get("flags")
    guest = claims.get("client_id") == ANON_CLIENT_ID or claims.get("account_tier") == ANON_ACCOUNT_TIER
    if guest or claims.get("managed_tools") is not True or not isinstance(flags, list):
        return frozenset()
    return frozenset(flag for flag in flags if isinstance(flag, str))


def _admitted() -> tuple[GatewaySkillEntry, ...]:
    if _gateway_origin() is None:
        return ()
    flags = _token_flags()
    return tuple(guide for guide in GUIDES if guide.gate in flags)


def _enabled(guide: GatewaySkillEntry, disabled: set[str]) -> bool:
    return guide.name not in disabled and guide.toolkit not in load_config().disabled_connectors


def cached_gateway_skill_rows(disabled: set[str]) -> list[tuple[str, str]]:
    """``(name, description)`` rows for the skills index."""
    return [(guide.name, clip_skill_description(guide.description))
            for guide in _admitted() if _enabled(guide, disabled)]


def list_gateway_skills() -> list[dict[str, Any]]:
    """``skills_list`` rows."""
    disabled = get_disabled_skill_names()
    return [{"name": guide.name, "description": guide.description, "category": GATEWAY_SKILL_NAMESPACE}
            for guide in _admitted() if _enabled(guide, disabled)]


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


def _http_get(url: str) -> tuple[int, dict]:
    """``(status, JSON object)``; the body is read, within ``MAX_FILE_BYTES``, only for a 200."""
    import requests  # health: allow PLC0415 -- 35 ms on every skills_tool import; only a gateway request needs it

    headers = {"Accept": "application/json", **managed_gateway_auth_headers(url)}
    if not str(headers.get("Authorization", "")).startswith("Bearer "):
        raise _Unavailable("no managed gateway bearer available")
    try:
        response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, allow_redirects=False, stream=True)
    except (requests.RequestException, OSError) as exc:
        raise _Unavailable(f"gateway skills request failed: {exc}") from exc
    with response:
        if response.status_code != 200:
            return response.status_code, {}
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
    return 200, payload


def _guide_reply(guide: GatewaySkillEntry, file_path: Optional[str], payload: dict) -> str:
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


def resolve_gateway_skill_view(name: str, file_path: Optional[str] = None) -> Optional[str]:
    """``skill_view`` answer for an admitted ``gateway:<slug>`` guide, or None when no admitted guide has that
    name (a local skill in a ``gateway`` category or a plugin skill then resolves as usual)."""
    namespace, slug = parse_qualified_name(name)
    if namespace != GATEWAY_SKILL_NAMESPACE or (origin := _gateway_origin()) is None:
        return None
    guide = next((guide for guide in _admitted() if guide.slug == slug), None)
    if guide is None:
        return None
    if not _enabled(guide, get_disabled_skill_names()):
        return _fail(f"Skill '{guide.name}' is disabled.")
    if file_path is not None and not any(_valid_linked_path(group, file_path) for group in LINKED_GROUPS):
        return _fail(f"Invalid file path '{file_path}'. Gateway guides link only Markdown files under "
                     "'references/' or 'examples/'.")
    query = f"?{urlencode({'file': file_path})}" if file_path is not None else ""
    try:
        status, payload = _http_get(f"{origin}/v1/skills/{quote(guide.slug, safe='')}{query}")
        if status in (401, 403):
            return _fail(f"Access to gateway skill '{guide.name}' was refused.")
        if status in (404, 410) and file_path is not None:
            return _fail(f"File '{file_path}' not found in skill '{guide.name}' (or the guide is no longer available).",
                         hint=f"Call skill_view('{guide.name}') to check availability and list its linked files.")
        if status in (404, 410):
            return _fail(f"Gateway skill '{guide.name}' is no longer available.")
        if status != 200:
            raise _Unavailable(f"gateway skills answered HTTP {status}")
        return _guide_reply(guide, file_path, payload)
    except _Unavailable as exc:
        return _fail(f"Gateway skill '{guide.name}' could not be loaded right now: {exc}")
