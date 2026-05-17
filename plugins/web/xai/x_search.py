#!/usr/bin/env python3
"""X Search tool backed by xAI's built-in ``x_search`` Responses API tool.

Registers when either xAI credential path is available (``XAI_API_KEY`` or ``hermes auth add
xai-oauth``). When ``x_search.provider`` is unset or ``"xai"``, an explicit ``XAI_API_KEY`` wins
(``prefer_api_key=True``) because OAuth answers ``/v1/responses`` without citations (#88040);
setting ``x_search.provider: "xai-oauth"`` honors OAuth first.
Date filters are validated client-side so malformed windows fail fast instead of burning a
billable call. Results carry ``degraded``: True when a narrowing filter was active AND xAI
returned no citations in either channel (answer came from model knowledge, not the X index).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timezone, UTC
from typing import Any, Dict, List, Optional, Tuple

import requests

from tools.registry import tool_error
from hermes_cli.auth_xai import resolve_xai_http_credentials
from hermes_cli.version_info import hermes_user_agent

logger = logging.getLogger(__name__)

# The resolver always returns a base URL; this covers a credential dict without one.
DEFAULT_XAI_OAUTH_BASE_URL = "https://api.x.ai/v1"
DEFAULT_X_SEARCH_MODEL = "grok-4.5"
DEFAULT_X_SEARCH_TIMEOUT_SECONDS = 180
DEFAULT_X_SEARCH_RETRIES = 2
X_SEARCH_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
MAX_HANDLES = 10


def _load_x_search_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
        raw = load_config().get("x_search")
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _get_x_search_reasoning_effort() -> Optional[str]:
    raw_value = _load_x_search_config().get("reasoning_effort")
    effort = str(raw_value).strip().lower() if raw_value is not None else ""
    if effort and effort not in X_SEARCH_REASONING_EFFORTS:
        allowed = ", ".join(X_SEARCH_REASONING_EFFORTS)
        raise ValueError(f"x_search.reasoning_effort must be one of: {allowed} (got {raw_value!r})")
    return effort or None


def _get_x_search_int(key: str, default: int, floor: int) -> int:
    try:
        return max(floor, int(_load_x_search_config().get(key, default)))
    except Exception:
        return default


def _resolve_xai_bearer() -> tuple[str, str, str]:
    """Return ``(api_key, base_url, source)``; ``source`` is ``"xai-oauth"`` or ``"xai"``. Raises RuntimeError
    when no credential is usable (expiry between registration and call -> clean tool error, not a 401).

    x_search is API-index access: when ``x_search.provider`` is unset (or ``"xai"``), an explicit
    ``XAI_API_KEY`` wins over subscription OAuth (``prefer_api_key=True``) because OAuth answers
    ``/v1/responses`` in a degraded Grok explanatory mode with no citations while the API key returns
    real posts (#88040). When the user explicitly selects ``x_search.provider: "xai-oauth"``, honor
    that choice (``prefer_api_key=False``) so OAuth is tried first.
    """
    configured_provider = str(_load_x_search_config().get("provider") or "").strip().lower()
    creds = resolve_xai_http_credentials(prefer_api_key=configured_provider != "xai-oauth")
    api_key = str(creds.get("api_key") or "").strip()
    if not api_key:
        raise RuntimeError(
            "No xAI credentials available. Run `hermes auth add xai-oauth` "
            "to sign in with your SuperGrok subscription, or set XAI_API_KEY."
        )
    base_url = str(creds.get("base_url") or DEFAULT_XAI_OAUTH_BASE_URL).strip().rstrip("/")
    return api_key, base_url, str(creds.get("provider") or "xai")


def check_x_search_requirements() -> bool:
    """True when xAI credentials resolve to a non-empty bearer (OAuth auto-refreshed)."""
    return bool(str(resolve_xai_http_credentials().get("api_key") or "").strip())


def _normalize_handles(handles: Optional[list[str]], field_name: str) -> list[str]:
    cleaned = [h for h in (str(handle or "").strip().lstrip("@") for handle in handles or []) if h]
    if len(cleaned) > MAX_HANDLES:
        raise ValueError(f"{field_name} supports at most {MAX_HANDLES} handles")
    return cleaned


def _parse_iso_date(value: str, field_name: str) -> Optional[date]:
    """Strict YYYY-MM-DD or None for blank (xAI silently accepts malformed dates and returns no citations)."""
    raw = value.strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"{field_name} must be YYYY-MM-DD (got {raw!r})") from exc


def _validate_date_range(from_date: str, to_date: str) -> None:
    """Both parse as YYYY-MM-DD; from <= to; from not after today UTC (to may be in the future)."""
    parsed_from, parsed_to = _parse_iso_date(from_date, "from_date"), _parse_iso_date(to_date, "to_date")
    if parsed_from and parsed_to and parsed_from > parsed_to:
        raise ValueError(
            f"from_date ({parsed_from.isoformat()}) must be on or before to_date ({parsed_to.isoformat()})"
        )
    today_utc = datetime.now(UTC).date()
    if parsed_from is not None and parsed_from > today_utc:
        raise ValueError(
            f"from_date ({parsed_from.isoformat()}) is in the future; "
            f"X Search only indexes past posts (today UTC is {today_utc.isoformat()})"
        )


def _message_contents(payload: dict[str, Any]):
    for item in payload.get("output", []) or []:
        if item.get("type") == "message":
            yield from item.get("content", []) or []


def _validate_output_schema(output_schema: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if output_schema is None:
        return None
    if not isinstance(output_schema, dict):
        raise ValueError("output_schema must be a JSON object")
    return output_schema


def _parse_structured_output(answer: str) -> Optional[Any]:
    if not answer or not answer.strip():
        return None
    try:
        return json.loads(answer)
    except json.JSONDecodeError:
        logger.warning("x_search structured output parse failed", exc_info=True)
        return None


def _extract_response_text(payload: dict[str, Any]) -> str:
    output_text = str(payload.get("output_text") or "").strip()
    if output_text:
        return output_text
    contents = (c for c in _message_contents(payload) if c.get("type") in {"output_text", "text"})
    parts = (str(c.get("text") or "").strip() for c in contents)
    return "\n\n".join(p for p in parts if p).strip()


def _extract_inline_citations(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "url": a.get("url", ""), "title": a.get("title", ""),
            "start_index": a.get("start_index"), "end_index": a.get("end_index"),
        }
        for content in _message_contents(payload)
        for a in content.get("annotations", []) or []
        if a.get("type") == "url_citation"
    ]


def _http_error_message(exc: requests.HTTPError) -> str:
    response = getattr(exc, "response", None)
    if response is None:
        return str(exc)
    try:
        payload = response.json()
    except Exception:
        payload = None
    if not isinstance(payload, dict):
        text = str(getattr(response, "text", "") or "").strip()
        return text[:500] if text else str(exc)
    code = str(payload.get("code") or "").strip()
    message = str(payload.get("error") or "").strip() or str(payload)
    return (f"{code}: {message}" if code and code not in message else message) or str(exc)


def _error_json(error: str, exc: BaseException) -> str:
    body = {"success": False, "provider": "xai", "tool": "x_search", "error": error}
    return json.dumps({**body, "error_type": type(exc).__name__}, ensure_ascii=False)


def _post_with_retries(url: str, headers: dict[str, str], payload: dict[str, Any]) -> requests.Response:
    """POST with retries on 5xx / timeout / connection errors; re-raises the last failure."""
    timeout_seconds = _get_x_search_int("timeout_seconds", DEFAULT_X_SEARCH_TIMEOUT_SECONDS, 30)
    max_retries = _get_x_search_int("retries", DEFAULT_X_SEARCH_RETRIES, 0)
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds)
            response.raise_for_status()
            return response
        except requests.HTTPError as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code is None or status_code < 500 or attempt >= max_retries:
                raise
            kind, detail = "upstream", _http_error_message(e)
        except (requests.ReadTimeout, requests.ConnectionError) as e:
            if attempt >= max_retries:
                raise
            kind, detail = "transient", e
        logger.warning("x_search %s failure on attempt %s/%s: %s", kind, attempt + 1, max_retries + 1, detail)
        time.sleep(min(5.0, 1.5 * (attempt + 1)))
    raise RuntimeError("x_search request did not return a response")


def _build_x_search_tool_def(
    allowed_x_handles, excluded_x_handles, from_date: str, to_date: str,
    enable_image_understanding: bool, enable_video_understanding: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Return ``(tool_def, active_filters)``; raises ValueError on invalid filters."""
    allowed = _normalize_handles(allowed_x_handles, "allowed_x_handles")
    excluded = _normalize_handles(excluded_x_handles, "excluded_x_handles")
    if allowed and excluded:
        raise ValueError("allowed_x_handles and excluded_x_handles cannot be used together")
    _validate_date_range(from_date, to_date)

    tool_def: dict[str, Any] = {"type": "x_search"}
    active_filters: list[str] = []
    filters = (("allowed_x_handles", allowed), ("excluded_x_handles", excluded),
               ("from_date", from_date.strip()), ("to_date", to_date.strip()))
    for key, value in filters:
        if value:
            tool_def[key] = value
            active_filters.append(key)
    if enable_image_understanding:
        tool_def["enable_image_understanding"] = True
    if enable_video_understanding:
        tool_def["enable_video_understanding"] = True
    return tool_def, active_filters


def x_search_tool(
    query: str,
    allowed_x_handles: Optional[list[str]] = None,
    excluded_x_handles: Optional[list[str]] = None,
    from_date: str = "",
    to_date: str = "",
    enable_image_understanding: bool = False,
    enable_video_understanding: bool = False,
    output_schema: Optional[dict[str, Any]] = None,
    instructions: str = "",
    previous_response_id: str = "",
    store: bool = False,
) -> str:
    if not query or not query.strip():
        return tool_error("query is required for x_search")
    try:
        api_key, base_url, source = _resolve_xai_bearer()
    except RuntimeError as exc:
        return tool_error(str(exc))
    try:
        tool_def, active_filters = _build_x_search_tool_def(
            allowed_x_handles, excluded_x_handles, from_date, to_date,
            enable_image_understanding, enable_video_understanding,
        )
        reasoning_effort = _get_x_search_reasoning_effort()
        validated_schema = _validate_output_schema(output_schema)
    except ValueError as exc:
        return tool_error(str(exc))

    try:
        instructions_value = instructions.strip()
        previous_response_id_value = previous_response_id.strip()
        if instructions_value and previous_response_id_value:
            logger.warning(
                "x_search instructions dropped because previous_response_id is present "
                "(mutually exclusive per xAI Responses API)"
            )
            instructions_value = ""

        payload: dict[str, Any] = {
            "model": str(_load_x_search_config().get("model") or "").strip() or DEFAULT_X_SEARCH_MODEL,
            "input": [{"role": "user", "content": query.strip()}],
            "tools": [tool_def],
            "store": bool(store) or bool(previous_response_id_value),
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        if instructions_value:
            payload["instructions"] = instructions_value
        if previous_response_id_value:
            payload["previous_response_id"] = previous_response_id_value
        if validated_schema is not None:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "output",
                    "schema": validated_schema,
                    "strict": True,
                }
            }

        headers = {
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
            "User-Agent": hermes_user_agent("Hermes-Agent"),
        }
        data = _post_with_retries(f"{base_url}/responses", headers, payload).json()
        answer = _extract_response_text(data)
        citations = list(data.get("citations") or [])
        inline_citations = _extract_inline_citations(data)
        structured_output = _parse_structured_output(answer) if validated_schema is not None else None
        # xAI returns 200 with a synthesized answer even when no posts match the narrowing
        # filters; with both citation channels empty the answer came from training data.
        degraded = bool(active_filters) and not citations and not inline_citations
        result = {
            "success": True, "provider": "xai", "credential_source": source, "tool": "x_search",
            "model": payload["model"], "query": query.strip(), "response_id": data.get("id"),
            "answer": answer, "structured_output": structured_output, "citations": citations,
            "inline_citations": inline_citations, "degraded": degraded,
            "degraded_reason": (
                f"no citations returned despite filters: {', '.join(active_filters)}" if degraded else None
            ),
        }
        return json.dumps(result, ensure_ascii=False)
    except requests.HTTPError as e:
        logger.error("x_search failed: %s", e, exc_info=True)
        return _error_json(_http_error_message(e), e)
    except requests.ReadTimeout as e:
        logger.error("x_search timed out: %s", e, exc_info=True)
        timeout = _get_x_search_int("timeout_seconds", DEFAULT_X_SEARCH_TIMEOUT_SECONDS, 30)
        return _error_json(f"xAI x_search timed out after {timeout} seconds", e)
    except Exception as e:
        logger.error("x_search failed: %s", e, exc_info=True)
        return _error_json(str(e), e)


X_SEARCH_SCHEMA = {
    "name": "x_search",
    "description": (
        "Search X (Twitter) posts, profiles and threads via xAI's built-in X Search. Read-only discovery only: use this for current "
        "discussion, reactions, or claims on public X rather than general web "
        "pages. Do not use it to post, reply, like, DM, upload media, delete, "
        "or inspect the user's authenticated X account — those require a "
        "separate authenticated X API surface outside this tool. Available "
        "when xAI credentials are configured (SuperGrok OAuth or XAI_API_KEY)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look up on X.",
            },
            "allowed_x_handles": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of X handles to include exclusively (max 10).",
            },
            "excluded_x_handles": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of X handles to exclude (max 10).",
            },
            "from_date": {
                "type": "string",
                "description": "Optional start date in YYYY-MM-DD format.",
            },
            "to_date": {
                "type": "string",
                "description": "Optional end date in YYYY-MM-DD format.",
            },
            "enable_image_understanding": {
                "type": "boolean",
                "description": "Whether xAI should analyze images attached to matching X posts.",
                "default": False,
            },
            "enable_video_understanding": {
                "type": "boolean",
                "description": "Whether xAI should analyze videos attached to matching X posts.",
                "default": False,
            },
            "output_schema": {
                "type": "object",
                "description": (
                    "Optional JSON Schema for structured output. When provided, xAI returns "
                    "the response as JSON conforming to this schema (strict mode); the parsed "
                    "result is exposed in the `structured_output` field while the raw JSON "
                    "string remains in `answer`."
                ),
            },
            "instructions": {
                "type": "string",
                "description": (
                    "Optional system-level instructions controlling response style "
                    "(language, tone, formatting). Separate from the search query itself. "
                    "Ignored when previous_response_id is also set."
                ),
            },
            "previous_response_id": {
                "type": "string",
                "description": (
                    "Optional response ID from a previous x_search call to continue the "
                    "conversation. The referenced response must have been created with "
                    "store=true. If instructions is also set, instructions is ignored."
                ),
            },
            "store": {
                "type": "boolean",
                "description": (
                    "Whether xAI should retain this response so it can be referenced later "
                    "via previous_response_id. Default is false for privacy. Set store=true "
                    "on the first call if you plan to chain follow-ups using response_id. "
                    "When previous_response_id is provided, the request is stored automatically."
                ),
                "default": False,
            },
        },
        "required": ["query"],
    },
}


def _handle_x_search(args, **kw):
    return x_search_tool(
        query=args.get("query", ""),
        allowed_x_handles=args.get("allowed_x_handles"),
        excluded_x_handles=args.get("excluded_x_handles"),
        from_date=args.get("from_date", ""),
        to_date=args.get("to_date", ""),
        enable_image_understanding=bool(args.get("enable_image_understanding", False)),
        enable_video_understanding=bool(args.get("enable_video_understanding", False)),
        output_schema=args.get("output_schema"),
        instructions=args.get("instructions", "") or "",
        previous_response_id=args.get("previous_response_id", "") or "",
        store=bool(args.get("store", False)),
    )
