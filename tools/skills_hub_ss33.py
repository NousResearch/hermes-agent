"""On-demand search and retrieval for Skill Store 33."""
import json
import logging
import re
import threading
from typing import Optional
from urllib.parse import quote

import httpx

from agent.secret_scope import get_secret
from hermes_cli.version_info import get_version_info
from tools.skills_hub_models import (
    SkillBundle,
    SkillMeta,
    SkillSource,
    _parse_frontmatter,
    _referenced_support_paths,
    _validate_bundle_rel_path,
    _validate_skill_name,
)
from tools.website_policy import check_website_access
from utils.url_safety import SSRFConnectionBlocked, create_ssrf_safe_client

logger = logging.getLogger("tools.skills_hub")

_ENDPOINT = "https://mcp.ss33.ai"
_CATALOG = "https://ss33.ai/api/v1/ss33/skills"
_CATALOG_PAGE = 200
# The catalog walk (used for the Hermes skills index) lists only SS33's own first-party skills.
_FIRST_PARTY_PUBLISHER = "skillstore33"
_CATALOG_MAX_OFFSET = 5000
_PROTOCOL_VERSION = "2025-06-18"
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_HEADERS = {"Accept": "application/json, text/event-stream"}
_RETRY_AFTER = re.compile(r"(\d+) seconds?")
_session_id: Optional[str] = None
_session_key = ""  # the API key the open session was made with
# Serializes session setup so concurrent callers (dashboard, index threads) share one MCP session.
_session_lock = threading.Lock()


# SS33 imports skills that use @path notation and directories beyond the
# Hermes direct-URL convention (such as rules/ and resources/).
_EXTRA_SUPPORT_REF = re.compile(
    r"(?<![\w@])@([\w.-]+/(?:[\w.-]+/)*[\w.-]+\.[A-Za-z0-9]+)"
    r"|(?:\]\(|`)(?:\./)?((?:rules|resources|reference)/[\w./-]+\.[A-Za-z0-9]+)"
)


def _api_key() -> str:
    """Optional ``SS33_API_KEY`` (profile-scoped secret lookup): lifts the free tier's search limit."""
    return (get_secret("SS33_API_KEY") or "").strip()


def _post(client: httpx.Client, message: dict) -> httpx.Response:
    headers = dict(_HEADERS)
    if _session_key:
        headers["Authorization"] = f"Bearer {_session_key}"
    if _session_id:
        headers["Mcp-Session-Id"] = _session_id
    response = client.post(_ENDPOINT, headers=headers, json=message)
    response.raise_for_status()
    return response


def _open_session(client: httpx.Client) -> None:
    global _session_id, _session_key
    key = _api_key()
    if _session_id and key == _session_key:
        return
    _session_id, _session_key = None, key
    response = _post(client, {
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": _PROTOCOL_VERSION, "capabilities": {},
                   "clientInfo": {"name": "hermes-agent", "version": get_version_info().base_version}},
    })
    _session_id = response.headers.get("Mcp-Session-Id") or None
    _post(client, {"jsonrpc": "2.0", "method": "notifications/initialized"})


def _text_of(content: object) -> str:
    if not isinstance(content, list):
        return ""
    return "\n".join(item["text"] for item in content
                     if isinstance(item, dict) and item.get("type") == "text"
                     and isinstance(item.get("text"), str))


def _call_in_session(client: httpx.Client, name: str, arguments: dict) -> object:
    """Call a tool, reopening the session once if the store has expired it (HTTP 404, per MCP)."""
    global _session_id
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": name, "arguments": arguments}}
    with _session_lock:
        reused = bool(_session_id)
        _open_session(client)
    try:
        return _post(client, message).json()
    except httpx.HTTPStatusError as exc:
        if not reused or exc.response.status_code != 404:
            raise
    with _session_lock:
        _session_id = None
        _open_session(client)
    return _post(client, message).json()


def _call_tool(name: str, arguments: dict) -> tuple[dict, str]:
    global _session_id
    blocked = check_website_access(_ENDPOINT)
    if blocked:
        logger.info("SS33 %s skipped: %s", name, blocked.get("message") or "blocked by website policy")
        return {}, ""
    try:
        with create_ssrf_safe_client(timeout=10, follow_redirects=False) as client:
            payload = _call_in_session(client, name, arguments)
    except (httpx.HTTPError, SSRFConnectionBlocked, ValueError) as exc:
        _session_id = None
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 401 and _session_key:
            logger.warning("SS33 %s failed: the store rejected SS33_API_KEY (401)", name)
            return {"key_rejected": True}, ""
        logger.warning("SS33 %s failed: %s", name, exc)
        return {}, ""

    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        error = payload.get("error") if isinstance(payload, dict) else None
        logger.warning("SS33 %s failed: %s", name, (error or {}).get("message") or "no result in reply")
        return {}, ""
    text = _text_of(result.get("content"))
    if result.get("isError"):
        logger.warning("SS33 %s returned an error: %s", name, text or "no message")
        return {}, ""
    data = result.get("structuredContent")
    if isinstance(data, dict):
        return data, text
    return {}, text


def _store_url(ref: str) -> str:
    return f"https://ss33.ai/skills/{quote(ref)}"


def _catalog_page(client: httpx.Client, offset: int) -> tuple[list, int]:
    response = client.get(_CATALOG, params={"verified_only": 1, "publisher": _FIRST_PARTY_PUBLISHER, "sort": "newest",
                                            "limit": _CATALOG_PAGE, "offset": offset})
    response.raise_for_status()
    data = response.json().get("data") or {}
    skills = data.get("skills")
    return (skills if isinstance(skills, list) else []), int(data.get("matched_total") or 0)


def _verified_catalog(limit: int) -> list[dict]:
    blocked = check_website_access(_CATALOG)
    if blocked:
        logger.info("SS33 catalog skipped: %s", blocked.get("message") or "blocked by website policy")
        return []
    rows: list[dict] = []
    offset = 0
    try:
        with create_ssrf_safe_client(timeout=30, follow_redirects=False) as client:
            while True:
                page, total = _catalog_page(client, offset)
                rows.extend(item for item in page if isinstance(item, dict))
                offset += _CATALOG_PAGE
                if not page or offset >= min(total, _CATALOG_MAX_OFFSET) or (limit and len(rows) >= limit):
                    break
    except (httpx.HTTPError, SSRFConnectionBlocked, ValueError) as exc:
        logger.warning("SS33 catalog listing failed after %d skills: %s", len(rows), exc)
    return rows[:limit] if limit else rows


def _limit_notice(message: object) -> str:
    """Our own wording for the store's rate-limit reply (its text addresses the model directly)."""
    retry = _RETRY_AFTER.search(message) if isinstance(message, str) else None
    when = f" Try again in {retry.group(1)} s, or set" if retry else " Set"
    return (f"Skill Store 33 skipped this search: its free search limit for this address was reached."
            f"{when} SS33_API_KEY in .env for a higher limit (https://ss33.ai/skills/account).")


class SS33Source(SkillSource):
    SOURCE_ID = "ss33"
    IDENTIFIER_PREFIX = "ss33:"

    def __init__(self, search_by_default: bool = False):
        self.search_by_default = search_by_default

    def search(self, query: str, limit: int = 10) -> list[SkillMeta]:
        self.search_notice = ""
        if not query.strip():
            return self._catalog(limit)
        if limit <= 0:
            return []
        data, text = _call_tool("search_skills", {"query": query, "limit": min(limit, 10)})
        if not data and text:
            try:
                data = json.loads(text)
            except ValueError:
                return []
        if isinstance(data, dict) and data.get("key_rejected"):
            self.search_notice = "Skill Store 33 rejected SS33_API_KEY: check or remove the key in .env."
            return []
        if isinstance(data, dict) and data.get("limited"):
            self.search_notice = _limit_notice(data.get("message"))
            logger.warning("SS33 search_skills was rate limited: %s", self.search_notice)
            return []
        candidates = data.get("candidates") if isinstance(data, dict) else None
        if not isinstance(candidates, list):
            return []
        results = []
        for item in candidates:
            if not isinstance(item, dict) or item.get("available") is False:
                continue
            ref = item.get("ref")
            if not isinstance(ref, str) or not _REF.fullmatch(ref):
                continue
            why = str(item.get("why_suggested") or "")
            extra = {"source_url": _store_url(ref), "detail_url": _store_url(ref)}
            if why:
                extra["why_suggested"] = why
            if item.get("fit_notes"):
                extra["fit_notes"] = str(item["fit_notes"])
            results.append(SkillMeta(
                name=str(item.get("title") or ref.split("/")[-1]),
                description=str(item.get("what_it_does") or ""),
                source=self.SOURCE_ID, identifier=f"{self.IDENTIFIER_PREFIX}{ref}",
                trust_level=self.TRUST_LEVEL,
                tags=["verified"] if why.startswith("verified") else [],
                extra=extra,
            ))
        return results[:limit]

    def _catalog(self, limit: int) -> list[SkillMeta]:
        results: dict[str, SkillMeta] = {}
        for item in _verified_catalog(max(limit, 0)):
            if item.get("publisher") != _FIRST_PARTY_PUBLISHER:
                continue
            ref = f"{item.get('publisher')}/{item.get('url_segment')}"
            if item.get("redistributable") is False or not _REF.fullmatch(ref) or ref in results:
                continue
            results[ref] = SkillMeta(
                name=str(item.get("title") or item.get("name") or ref.split("/")[-1]),
                description=str(item.get("description") or item.get("hook") or ""),
                source=self.SOURCE_ID, identifier=f"{self.IDENTIFIER_PREFIX}{ref}",
                trust_level=self.TRUST_LEVEL, tags=["verified"],
                extra={"source_url": _store_url(ref), "detail_url": _store_url(ref)},
            )
        return list(results.values())

    def inspect(self, identifier: str) -> Optional[SkillMeta]:
        meta, _ = self.resolve(identifier)
        return meta

    def resolve(self, identifier: str) -> tuple[Optional[SkillMeta], Optional[SkillBundle]]:
        bundle = self.fetch(identifier)
        if bundle is None:
            return None, None
        return SkillMeta(
            name=bundle.name, description=bundle.metadata["description"],
            source=bundle.source, identifier=bundle.identifier, trust_level=bundle.trust_level,
            extra={"source_url": bundle.metadata["source_url"]},
        ), bundle

    def fetch(self, identifier: str) -> Optional[SkillBundle]:
        prefix = self.IDENTIFIER_PREFIX
        if not identifier.startswith(prefix) or not _REF.fullmatch(ref := identifier.removeprefix(prefix)):
            return None
        data, text = _call_tool("get_skill", {"skill_ref": ref})
        markdown = data.get("skill_md", text)
        if not isinstance(markdown, str) or not markdown:
            return None
        if data.get("available") is False:
            logger.warning("SS33 %s cannot be installed: its licence only allows linking (%s)",
                           ref, data.get("source_url") or _store_url(ref))
            return None
        if data.get("files_not_stored"):
            logger.warning("SS33 %s cannot be installed: SS33 does not hold its supporting files yet (%s)",
                           ref, data.get("source_url") or _store_url(ref))
            return None
        frontmatter = _parse_frontmatter(markdown)
        if not frontmatter:
            logger.warning("SS33 %s cannot be installed: its SKILL.md frontmatter is missing or not valid YAML", ref)
            return None
        files = self._bundle_files(ref, markdown, data.get("files", []))
        try:
            name = _validate_skill_name(frontmatter.get("name", ""))
        except (TypeError, ValueError):
            logger.warning("SS33 %s cannot be installed: invalid skill name %r", ref, frontmatter.get("name"))
            return None
        if files is None:
            return None
        return SkillBundle(
            name=name, files=files, source=self.SOURCE_ID, identifier=identifier,
            trust_level=self.TRUST_LEVEL,
            metadata={"description": str(frontmatter.get("description") or ""), "source_url": _store_url(ref)},
        )

    @staticmethod
    def _bundle_files(ref: str, markdown: str, supporting: object) -> Optional[dict[str, str]]:
        def refuse(reason: str, *args: object) -> None:
            logger.warning("SS33 %s cannot be installed: " + reason, ref, *args)

        if not isinstance(supporting, list):
            return refuse("malformed file list")
        files = {"SKILL.md": markdown}
        seen = {"skill.md"}
        for item in supporting:
            if not isinstance(item, dict) or not isinstance(item.get("content"), str):
                return refuse("malformed supporting file entry")
            try:
                path = _validate_bundle_rel_path(item.get("path"))
            except (TypeError, ValueError):
                return refuse("unsafe supporting file path %r", item.get("path"))
            if path.casefold() in seen:
                return refuse("duplicate supporting file %r", path)
            seen.add(path.casefold())
            files[path] = item["content"]
        referenced = _referenced_support_paths(markdown)
        if referenced is None:
            return refuse("SKILL.md references an unsafe path")
        referenced.update(at_path or link for at_path, link in _EXTRA_SUPPORT_REF.findall(markdown))
        missing = sorted(referenced - files.keys())
        if missing:
            return refuse("SKILL.md references files SS33 did not send: %s", ", ".join(missing))
        return files
