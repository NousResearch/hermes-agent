"""Vercel AI Gateway model catalog for the /model picker.

Split out of ``hermes_cli.models`` to keep that module under its line budget. Helpers
still defined there (``_fetch_live_catalog_index``, ``_urlopen_model_catalog_request``,
``_ai_gateway_catalog_cache``, ``_zero_priced``) are looked up on ``hermes_cli.models``
at call time so ``patch("hermes_cli.models.<name>")`` mocks keep intercepting.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from hermes_cli.models_catalog_static import VERCEL_AI_GATEWAY_MODELS

logger = logging.getLogger(__name__)


def _ai_gateway_model_is_free(pricing: Any) -> bool:
    from hermes_cli.models import _zero_priced
    return _zero_priced(pricing, ("input", "output"), "0")


def _ai_gateway_models_cache_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "ai_gateway_models.json"


def _load_ai_gateway_models_disk_cache():
    """Last successful live AI Gateway catalog (ids + tags); None if absent/corrupt."""
    try:
        data = json.loads(_ai_gateway_models_cache_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    out = [(str(m[0]), str(m[1])) for m in data if isinstance(m, (list, tuple)) and len(m) == 2]
    return out or None


def _save_ai_gateway_models_disk_cache(curated):
    try:
        p = _ai_gateway_models_cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([[a, b] for a, b in curated]), encoding="utf-8")
    except (OSError, TypeError):
        logger.warning("could not write the AI Gateway model cache", exc_info=True)


def fetch_ai_gateway_models(
    timeout: float = 8.0, *, force_refresh: bool = False) -> list[tuple[str, str]]:
    """Return the AI Gateway picker list: all live models, curated first, disk-cached."""
    from hermes_cli import models as m

    if m._ai_gateway_catalog_cache is not None and not force_refresh:
        return list(m._ai_gateway_catalog_cache)

    from hermes_constants import AI_GATEWAY_BASE_URL

    fallback = list(VERCEL_AI_GATEWAY_MODELS)
    live = m._fetch_live_catalog_index(
        f"{AI_GATEWAY_BASE_URL.rstrip('/')}/models", timeout, m._urlopen_model_catalog_request)
    if live is None:
        return list(m._ai_gateway_catalog_cache or _load_ai_gateway_models_disk_cache() or fallback)
    _, live_by_id = live
    # Docs (AI Gateway): the catalog is the language models with tool-use support.
    live_by_id = {
        mid: item for mid, item in live_by_id.items()
        if item.get("type") == "language" and "tool-use" in (item.get("tags") or [])}

    # Curated entries first (their order + tags), the rest alphabetically.
    fallback_desc = dict(fallback)
    fallback_order = {pid: i for i, (pid, _) in enumerate(fallback)}
    curated = [
        (pid, fallback_desc.get(pid) or ("free" if _ai_gateway_model_is_free(item.get("pricing")) else ""))
        for pid, item in live_by_id.items()]
    if not curated:
        return list(m._ai_gateway_catalog_cache or _load_ai_gateway_models_disk_cache() or fallback)
    curated.sort(key=lambda x: (0, fallback_order[x[0]]) if x[0] in fallback_order else (1, x[0]))

    # A free Moonshot model in the live catalog is auto-promoted to #1 as "recommended".
    free_moonshot = next(
        (mid for mid, item in live_by_id.items()
         if mid.startswith("moonshotai/") and _ai_gateway_model_is_free(item.get("pricing"))),
        None)
    if free_moonshot:
        curated = [(free_moonshot, "recommended")] + [(mid, desc) for mid, desc in curated if mid != free_moonshot]
    elif curated:
        curated[0] = (curated[0][0], "recommended")
    m._ai_gateway_catalog_cache = curated
    _save_ai_gateway_models_disk_cache(curated)
    return list(curated)


def ai_gateway_model_ids(*, force_refresh: bool = False) -> list[str]:
    """Return just the AI Gateway model-id strings."""
    return [mid for mid, _ in fetch_ai_gateway_models(force_refresh=force_refresh)]
