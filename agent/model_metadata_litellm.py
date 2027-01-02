"""LiteLLM proxy ``/model/info`` capability probe (sibling of ``model_metadata``).

A LiteLLM proxy serves deployments under operator-chosen aliases (``team-vision``) that no
public catalog knows, but its ``/model/info`` route reports each deployment's capabilities
from LiteLLM's own model map. Any key the proxy accepts can read the models it may call.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import httpx

from agent import model_metadata_http
from agent.cache_bounds import evict_oldest
from agent.credential_persistence import fingerprint_secret_value
from agent.model_metadata_auth import probe_headers

logger = logging.getLogger(__name__)

# (base URL, auth fingerprint) -> ({model_name: [model_info, ...]} or None, monotonic_ts).
# Negative results are memoized too: a custom endpoint that is not LiteLLM answers 404 once
# per TTL instead of once per image turn.
_MODEL_INFO_TTL_SECONDS = 300.0
_MODEL_INFO_MAX_ENTRIES = 64
_MODEL_INFO_CACHE: dict[tuple[str, str], tuple[Optional[dict[str, list[dict]]], float]] = {}


def _deployments_by_name(payload: Any) -> Optional[dict[str, list[dict]]]:
    """``model_name -> [model_info, ...]`` from a LiteLLM ``/model/info`` body, None for any other shape."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None
    by_name: dict[str, list[dict]] = {}
    for entry in data:
        if isinstance(entry, dict) and isinstance(entry.get("model_name"), str) and isinstance(entry.get("model_info"), dict):
            by_name.setdefault(entry["model_name"], []).append(entry["model_info"])
    return by_name or None


def _model_info(base_url: str, api_key: object) -> Optional[dict[str, list[dict]]]:
    from agent.model_metadata import _server_root

    # Auth and TLS settings are configured for the URL as written (with ``/v1``), not for its root.
    headers = probe_headers(api_key, base_url)
    cache_key = (base_url, fingerprint_secret_value(repr(sorted(headers.items()))) or "")
    now = time.monotonic()
    cached = _MODEL_INFO_CACHE.get(cache_key)
    if cached is not None and now - cached[1] < _MODEL_INFO_TTL_SECONDS:
        return cached[0]
    result = None
    try:
        resp = model_metadata_http.get(f"{_server_root(base_url)}/model/info", headers=headers, timeout=3.0,
                                       verify=model_metadata_http.resolve_verify(base_url))
        if resp.status_code == 200:
            result = _deployments_by_name(resp.json())
    except (httpx.HTTPError, OSError, ValueError) as exc:  # DeadlineExpired is an OSError
        logger.debug("LiteLLM /model/info probe failed: %s", type(exc).__name__)
    evict_oldest(_MODEL_INFO_CACHE, cache_key, lambda value: value[1], _MODEL_INFO_MAX_ENTRIES)
    _MODEL_INFO_CACHE[cache_key] = (result, now)
    return result


def query_litellm_supports_vision(model: str, base_url: str, api_key: object = "") -> Optional[bool]:
    """True/False when the LiteLLM deployments behind ``model`` that report ``supports_vision`` agree;
    None when the endpoint is not LiteLLM, the alias is unknown or unreported, or deployments disagree."""
    if not model or not base_url:
        return None
    deployments = (_model_info(base_url, api_key) or {}).get(model, [])
    verdicts = {info.get("supports_vision") for info in deployments} - {None}
    if len(verdicts) != 1:
        return None
    verdict = verdicts.pop()
    return verdict if isinstance(verdict, bool) else None
