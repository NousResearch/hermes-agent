"""Parallel.ai web search (sync ``Parallel`` SDK) + async extract (``AsyncParallel``).

Env: ``PARALLEL_API_KEY`` (https://parallel.ai), optional
``PARALLEL_SEARCH_MODE`` accepts v1 modes and legacy names with their Beta semantics.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Dict, List

from plugins.web._common import (
    SEARCH_LIMIT_CAP, BaseWebSearchProvider, cached_sdk_client, document, keyless_extract, keyless_search,
    keyless_variant_schema, provider_env, run_extract_async, run_search, search_ok, use_keyless, vendor_error_entry, web_hit,
)

logger = logging.getLogger(__name__)

_MISSING_KEY = "PARALLEL_API_KEY environment variable not set. Get your API key at https://parallel.ai"


def _client(slot: str, cls_name: str) -> Any:
    def _factory(api_key: str) -> Any:
        import parallel  # deliberately lazy
        return getattr(parallel, cls_name)(api_key=api_key)

    # The key is checked before the SDK is ensured (cached_sdk_client): without a key the
    # error names the key, not an install the user may not be allowed to run.
    return cached_sdk_client(slot, "PARALLEL_API_KEY", _MISSING_KEY, "parallel-web", _factory)


def _get_sync_client() -> Any:
    return _client("_parallel_client", "Parallel")


def _get_async_client() -> Any:
    return _client("_async_parallel_client", "AsyncParallel")


_V1_SEARCH_MODES = {"turbo", "fast", "basic", "advanced"}
_SEARCH_MODE_ALIASES = {
    "agentic": "advanced",
    "one-shot": "basic",
    "fast": "basic",
    "v1-fast": "fast",
}


def _resolve_search_mode() -> str:
    """Translate configured modes to their semantically equivalent v1 value.

    Bare ``fast`` retains its legacy Beta meaning (v1 ``basic``). The new v1
    ``fast`` mode is available only through the explicit ``v1-fast`` alias.
    """
    mode = os.getenv("PARALLEL_SEARCH_MODE", "agentic").lower().strip()
    mode = _SEARCH_MODE_ALIASES.get(mode, mode)
    return mode if mode in _V1_SEARCH_MODES else "advanced"


class ParallelWebSearchProvider(BaseWebSearchProvider):
    """Parallel.ai search + async extract provider."""

    NAME = "parallel"
    DISPLAY_NAME = "Parallel"
    KEY_ENV = "PARALLEL_API_KEY"
    EXTRACT = True
    KEYLESS = True

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        def _body() -> dict[str, Any]:
            if use_keyless("parallel", provider_env("PARALLEL_API_KEY")):
                return keyless_search("Parallel", "parallel", query, limit, logger)
            mode = _resolve_search_mode()
            logger.info("Parallel search: '%s' (mode=%s, limit=%d)", query, mode, limit)
            response = _get_sync_client().search(
                search_queries=[query],
                objective=query,
                mode=mode,
                advanced_settings={"max_results": min(limit, SEARCH_LIMIT_CAP)},
            )
            return search_ok([
                web_hit(r.url or "", r.title or "", " ".join(r.excerpts or []), i + 1)
                for i, r in enumerate(response.results or [])
            ])

        return run_search("Parallel", logger, _body, sdk=True)

    async def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        async def _body() -> list[dict[str, Any]]:
            if use_keyless("parallel", provider_env("PARALLEL_API_KEY")):
                # Keyless ring is blocking HTTP — hop off the event loop.
                return await asyncio.to_thread(keyless_extract, "Parallel", "parallel", urls, logger)
            logger.info("Parallel extract: %d URL(s)", len(urls))
            response = await _get_async_client().extract(
                urls=urls,
                advanced_settings={"full_content": True},
            )
            results = [document(r.url or "", r.title or "", r.full_content or "\n\n".join(r.excerpts or [])) for r in response.results or []]
            return results + [
                vendor_error_entry(e.url or "", status=getattr(e, "http_status_code", None), reason=e.error_type, body=e.content)
                for e in response.errors or []
            ]

        return await run_extract_async("Parallel", logger, urls, _body, sdk=True)

    def get_setup_schema(self) -> dict[str, Any]:
        return keyless_variant_schema(
            "Parallel", "PARALLEL_API_KEY", "https://parallel.ai",
            free_tag="Objective-tuned search + page extraction on Parallel's anonymous free tier. Rate-limited under burst load.",
            paid_tag="Objective-tuned search + parallel page extraction via the Parallel SDK. Unthrottled, guaranteed service.",
        )
