"""OpenRouter Web Search — search-only provider backed by OpenRouter's server-side
``openrouter:web_search`` tool (https://openrouter.ai/docs/guides/features/web-search).

Config: ``web.search_backend: "openrouter"`` (or ``web.backend: "openrouter"``).
Optional ``web.openrouter`` knobs:
- ``model`` (default ``google/gemini-3.8-flash``)
- ``engine`` (``"auto"`` | ``"exa"`` | ``"native"``, default ``"auto"``)
- ``search_context_size`` (``"low"`` | ``"medium"`` | ``"high"``, optional)
- ``allowed_domains`` / ``excluded_domains`` (optional domain filter lists)
- ``timeout`` (default ``60`` seconds)

Auth: reuses ``OPENROUTER_API_KEY`` (and optional ``OPENROUTER_BASE_URL``) through
Hermes's profile-scoped secret helpers. Search-only — pair with Firecrawl / Tavily /
Exa / Parallel / Keenable for ``web_extract``.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

import httpx

from agent.web_search_provider import WebSearchProvider, get_provider_env
from hermes_cli.config import load_config_readonly
from hermes_cli.version_info import hermes_user_agent
from hermes_constants import OPENROUTER_BASE_URL

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "google/gemini-3.8-flash"
DEFAULT_ENGINE = "auto"
DEFAULT_TIMEOUT = 60.0
_MAX_RESULTS_CAP = 25  # OpenRouter Exa engine supports up to 25 results (10 base + 15 extra)
_MAX_SNIPPET_CHARS = 300
_VALID_ENGINES = frozenset({"auto", "exa", "native"})
_VALID_CONTEXT_SIZES = frozenset({"low", "medium", "high"})

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\s+")


def _load_openrouter_web_config() -> dict[str, Any]:
    """Read ``web.openrouter`` from config.yaml (returns {} on miss)."""
    try:
        cfg: Any = load_config_readonly()
        for key in ("web", "openrouter"):
            cfg = cfg.get(key) if isinstance(cfg, dict) else None
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("Could not load web.openrouter config: %s", exc)
        return {}


def _coerce_domain_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_timeout(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _row(title: str, url: str, description: str, position: int) -> dict[str, Any]:
    return {"title": title, "url": url, "description": description, "position": position}


def _search_ok(web_results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"success": True, "data": {"web": web_results}}


def _search_fail(error: str) -> dict[str, Any]:
    return {"success": False, "error": error}


def _trim_snippet(text: str, max_chars: int = _MAX_SNIPPET_CHARS) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


class OpenRouterWebSearchProvider(WebSearchProvider):
    """Calls OpenRouter ``/chat/completions`` with ``tools=[{"type": "openrouter:web_search"}]``
    and ``tool_choice="required"`` so every ``web_search`` call performs a real search rather
    than answering from parametric memory. Prefers structured JSON results enriched with
    server-grounded ``url_citation`` annotations, falling back to annotations and top-level
    ``citations``."""

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def display_name(self) -> str:
        return "OpenRouter Web Search"

    def is_available(self) -> bool:
        """Cheap profile-scoped check: True when OPENROUTER_API_KEY is set."""
        return bool(get_provider_env("OPENROUTER_API_KEY"))

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return False

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        api_key = get_provider_env("OPENROUTER_API_KEY")
        if not api_key:
            return _search_fail("OPENROUTER_API_KEY is not set. Get a key at https://openrouter.ai/keys")

        clamped_limit = max(1, min(_coerce_int(limit, 5), _MAX_RESULTS_CAP))
        cfg = _load_openrouter_web_config()
        model = (cfg["model"].strip() if isinstance(cfg.get("model"), str) else "") or DEFAULT_MODEL

        tool_spec, config_error = self._build_tool_spec(cfg, max_results=clamped_limit)
        if config_error is not None:
            return _search_fail(config_error)

        base_url = (get_provider_env("OPENROUTER_BASE_URL") or OPENROUTER_BASE_URL).strip().rstrip("/")
        timeout = _coerce_timeout(cfg.get("timeout", DEFAULT_TIMEOUT), DEFAULT_TIMEOUT)
        payload: dict[str, Any] = {
            "model": model,
            "tools": [tool_spec],
            "tool_choice": "required",
            "messages": [{"role": "user", "content": self._build_prompt(query, clamped_limit)}],
        }

        logger.info("OpenRouter web search via %s: '%s' (limit=%d, model=%s)", base_url, query, clamped_limit, model)
        data, error = self._post_chat_completions(base_url, payload, api_key, timeout)
        if error is not None:
            return error

        api_error = data.get("error") if isinstance(data, dict) else None
        if isinstance(api_error, dict):
            err_msg = api_error.get("message") or api_error.get("code") or "unknown error"
            logger.warning("OpenRouter web search returned error envelope: %s", err_msg)
            return _search_fail(f"OpenRouter returned an error: {err_msg}")

        return _search_ok(self._extract_results(data, limit=clamped_limit))

    @staticmethod
    def _build_tool_spec(cfg: dict[str, Any], *, max_results: int) -> tuple[dict[str, Any], Optional[str]]:
        raw_engine = cfg.get("engine", DEFAULT_ENGINE)
        engine = (raw_engine.strip().lower() if isinstance(raw_engine, str) else "") or DEFAULT_ENGINE
        if engine not in _VALID_ENGINES:
            allowed = ", ".join(sorted(_VALID_ENGINES))
            return {}, f"Invalid web.openrouter.engine '{raw_engine}' (expected one of: {allowed})."

        params: dict[str, Any] = {"engine": engine, "max_results": max_results}

        raw_ctx = cfg.get("search_context_size")
        if isinstance(raw_ctx, str) and raw_ctx.strip():
            ctx_size = raw_ctx.strip().lower()
            if ctx_size not in _VALID_CONTEXT_SIZES:
                allowed_ctx = ", ".join(sorted(_VALID_CONTEXT_SIZES))
                return {}, f"Invalid web.openrouter.search_context_size '{raw_ctx}' (expected one of: {allowed_ctx})."
            params["search_context_size"] = ctx_size

        if allowed_domains := _coerce_domain_list(cfg.get("allowed_domains")):
            params["allowed_domains"] = allowed_domains
        if excluded_domains := _coerce_domain_list(cfg.get("excluded_domains")):
            params["excluded_domains"] = excluded_domains

        return {"type": "openrouter:web_search", "parameters": params}, None

    @staticmethod
    def _post_chat_completions(
        base_url: str,
        payload: dict[str, Any],
        api_key: str,
        timeout: float,
    ) -> tuple[Any, Optional[dict[str, Any]]]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/NousResearch/hermes-agent",
            "X-Title": "Hermes Agent",
            "User-Agent": hermes_user_agent("Hermes-Agent"),
        }
        try:
            resp = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            try:
                body = exc.response.text[:300] if exc.response is not None else ""
            except (AttributeError, UnicodeDecodeError, ValueError):
                body = ""
            logger.warning("OpenRouter web search HTTP %d: %s", status, body)
            return None, _search_fail(f"OpenRouter web search returned HTTP {status}: {body}".rstrip())
        except httpx.RequestError as exc:
            logger.warning("OpenRouter web search request error: %s", exc)
            return None, _search_fail(f"Could not reach OpenRouter: {exc}")

        try:
            return resp.json(), None
        except (ValueError, TypeError) as exc:
            logger.warning("OpenRouter web search bad JSON: %s", exc)
            return None, _search_fail("Could not parse OpenRouter chat completions reply as JSON")

    @staticmethod
    def _build_prompt(query: str, limit: int) -> str:
        return (
            "Use the web search tool to find current information for the query below, then respond with ONLY a single "
            "JSON object — no prose, no markdown fences, no inline citation links — matching this exact schema:\n\n"
            '{"results": [{"title": "string", "url": "string", "description": "1-2 sentence summary"}]}\n\n'
            f"Return at most {limit} results, ordered by relevance, with absolute https:// URLs from the search results. "
            'If no usable results exist, return {"results": []}.\n\n'
            f"Query: {query}"
        )

    @classmethod
    def _extract_results(cls, response_data: Any, *, limit: int) -> list[dict[str, Any]]:
        if not isinstance(response_data, dict):
            return []

        content_text, annotations = cls._extract_message_parts(response_data)
        ann_rows = cls._results_from_annotations(annotations, limit=limit)
        ann_by_url = {row["url"]: row for row in ann_rows}

        if content_text:
            parsed = cls._try_parse_json_results(content_text, limit=limit, fallback_meta=ann_by_url)
            if parsed is not None:
                return parsed

        if ann_rows:
            return ann_rows

        citations = response_data.get("citations") or []
        if isinstance(citations, list):
            seen: set[str] = set()
            rows: list[dict[str, Any]] = []
            for url in citations:
                if not isinstance(url, str):
                    continue
                clean_url = url.strip()
                if not clean_url or clean_url in seen:
                    continue
                seen.add(clean_url)
                rows.append(_row("", clean_url, "", len(rows) + 1))
                if len(rows) >= limit:
                    break
            return rows
        return []

    @staticmethod
    def _extract_message_parts(response_data: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        choices = response_data.get("choices")
        if not isinstance(choices, list) or not choices:
            return "", []
        first = choices[0] if isinstance(choices[0], dict) else {}
        raw_message = first.get("message")
        message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}

        raw_content = message.get("content")
        if isinstance(raw_content, str):
            text = raw_content.strip()
        elif isinstance(raw_content, list):
            parts = [
                part.get("text", "")
                for part in raw_content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            text = "\n".join(p.strip() for p in parts if p.strip())
        else:
            text = ""

        raw_annotations = message.get("annotations")
        annotations = [a for a in raw_annotations if isinstance(a, dict)] if isinstance(raw_annotations, list) else []
        return text, annotations

    @staticmethod
    def _try_parse_json_results(
        text: str,
        *,
        limit: int,
        fallback_meta: dict[str, dict[str, Any]],
    ) -> Optional[list[dict[str, Any]]]:
        match = _JSON_BLOCK_RE.search(text)
        candidates = [text] + ([match.group(0)] if match and match.group(0) != text else [])
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except (json.JSONDecodeError, ValueError):
                continue
            results = parsed.get("results") if isinstance(parsed, dict) else None
            if not isinstance(results, list):
                continue
            normalized: list[dict[str, Any]] = []
            seen: set[str] = set()
            for row in results:
                if not isinstance(row, dict):
                    continue
                url = str(row.get("url", "")).strip()
                if not url or url in seen:
                    continue
                seen.add(url)
                meta = fallback_meta.get(url, {})
                title = str(row.get("title", "")).strip() or str(meta.get("title", "")).strip()
                description = str(row.get("description", "")).strip() or str(meta.get("description", "")).strip()
                normalized.append(_row(title, url, description, len(normalized) + 1))
                if len(normalized) >= limit:
                    break
            return normalized
        return None

    @staticmethod
    def _results_from_annotations(annotations: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        for ann in annotations:
            if ann.get("type") != "url_citation":
                continue
            raw_citation = ann.get("url_citation")
            citation: dict[str, Any] = raw_citation if isinstance(raw_citation, dict) else ann
            url = str(citation.get("url", "")).strip()
            if not url or url in seen:
                continue
            seen.add(url)
            title = str(citation.get("title", "")).strip()
            raw_snippet = citation.get("content") or citation.get("snippet") or ""
            description = _trim_snippet(str(raw_snippet)) if isinstance(raw_snippet, str) and raw_snippet.strip() else ""
            results.append(_row(title, url, description, len(results) + 1))
            if len(results) >= limit:
                break
        return results

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "paid",
            "tag": (
                "Agentic web search via OpenRouter (openrouter:web_search — Exa or native provider search); "
                "reuses OPENROUTER_API_KEY, search only."
            ),
            "env_vars": [
                {
                    "key": "OPENROUTER_API_KEY",
                    "prompt": "OpenRouter API key",
                    "url": "https://openrouter.ai/keys",
                }
            ],
        }
