"""The two Exa tools that ``web_search`` / ``web_extract`` do not cover: filtered search and Agent runs."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from plugins.web._common import provider_env, run_search, search_ok, web_hit
from plugins.web.exa.provider import _get_exa_client
from tools.context import is_interrupted

logger = logging.getLogger(__name__)

_AGENT_POLL_SECONDS = 2.0
_AGENT_TIMEOUT_SECONDS = 600.0

_FILTERS = (
    "type", "category", "include_domains", "exclude_domains", "start_published_date", "end_published_date",
    "include_text", "exclude_text", "user_location",
)
# https://docs.exa.ai/reference/search: with these categories Exa answers 400 to the whole call.
_ENTITY_CATEGORIES = ("company", "people")
_NOT_FOR_ENTITIES = ("exclude_domains", "start_published_date", "end_published_date")


def _list_of_strings(description: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": description}


ADVANCED_SEARCH_SCHEMA = {
    "name": "web_search_advanced",
    "description": (
        "Web search (Exa) with filters: publication dates, domains, category, required text, country. Use it when "
        "the question names a time range, a source to include or exclude, or a kind of document; otherwise use web_search."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "num_results": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
            "type": {"type": "string", "enum": ["auto", "fast", "instant"], "description": "Quality (auto) or speed."},
            "category": {
                "type": "string",
                "enum": ["company", "news", "publication", "personal site", "financial report", "people"],
                "description": "company and people ignore the date filters and exclude_domains.",
            },
            "include_domains": _list_of_strings("Only these domains."),
            "exclude_domains": _list_of_strings("None of these domains."),
            "start_published_date": {"type": "string", "description": "YYYY-MM-DD"},
            "end_published_date": {"type": "string", "description": "YYYY-MM-DD"},
            "include_text": _list_of_strings("Text every result must contain."),
            "exclude_text": _list_of_strings("Text no result may contain."),
            "user_location": {"type": "string", "description": "Two-letter country code."},
            "enable_summary": {"type": "boolean", "description": "Add a written summary of each page."},
        },
        "required": ["query"],
    },
}

AGENT_RUN_SCHEMA = {
    "name": "exa_agent_run",
    "description": (
        "Hand a research, list-building or enrichment task to an Exa Agent, which searches in several passes and "
        "returns a cited answer. Takes up to 10 minutes and is billed per run; use web_search for a single lookup."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "instructions": {"type": "string", "description": "What to find out, in plain language."},
            "output_schema": {"type": "object", "description": "JSON Schema the answer must follow."},
        },
        "required": ["instructions"],
    },
}


def has_exa_key() -> bool:
    return bool(provider_env("EXA_API_KEY"))


def _advanced_search(args: dict[str, Any]) -> dict[str, Any]:
    filters = {name: args[name] for name in _FILTERS if args.get(name) is not None}
    ignored = [name for name in _NOT_FOR_ENTITIES if name in filters] if args.get("category") in _ENTITY_CATEGORIES else []
    for name in ignored:
        del filters[name]
    summary = bool(args.get("enable_summary"))
    response = _get_exa_client().search(
        args.get("query", ""), num_results=int(args.get("num_results") or 10),
        contents={"highlights": True, **({"summary": True} if summary else {})}, **filters)
    result = search_ok([
        {**web_hit(r.url or "", r.title or "", " ".join(r.highlights or []), i + 1),
         **({"published_date": r.published_date} if r.published_date else {}),
         **({"summary": r.summary or ""} if summary else {})}
        for i, r in enumerate(response.results or [])
    ])
    # Named in the answer, or the model would take the results for filtered ones.
    return {**result, "ignored_filters": ignored} if ignored else result


def _agent_run(args: dict[str, Any]) -> dict[str, Any]:
    runs = _get_exa_client().agent.runs
    run = runs.create(query=args.get("instructions", ""), output_schema=args.get("output_schema"))
    deadline = time.monotonic() + _AGENT_TIMEOUT_SECONDS
    while run.status not in ("completed", "failed", "cancelled"):
        stopped = "Interrupted" if is_interrupted() else "Timed out" if time.monotonic() > deadline else None
        if stopped:
            runs.cancel(run.id)  # an abandoned run keeps billing
            return {"success": False, "error": stopped, "run_id": run.id}
        time.sleep(_AGENT_POLL_SECONDS)
        run = runs.get(run.id)
    details = run.model_dump(mode="json", exclude_none=True, include={"status", "output", "cost_dollars", "error"})
    return {"success": run.status == "completed", "run_id": run.id, **details}


def handle_advanced_search(args: dict[str, Any], **_: Any) -> str:
    return json.dumps(run_search("Exa", logger, lambda: _advanced_search(args), sdk=True), ensure_ascii=False)


def handle_agent_run(args: dict[str, Any], **_: Any) -> str:
    return json.dumps(run_search("Exa Agent", logger, lambda: _agent_run(args), sdk=True), ensure_ascii=False)
