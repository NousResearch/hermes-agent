"""Canonical ``SessionAuthority`` live-session OAuth credential refresh helper."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def refresh_authority_provider_credentials(
    authority: Any,
    provider: str,
    method_name: str,
    kwargs: dict[str, Any],
    *,
    owner_home: Optional[Path] = None,
) -> int:
    """Refresh cached OAuth clients on resident agents belonging to *(provider, owner_home)*."""
    from hermes_constants import hermes_home_key

    slug = (provider or "").strip().lower()
    runner = getattr(authority, "runner", None)
    cache = getattr(runner, "_agent_cache", None) if runner is not None else None
    if not isinstance(cache, dict):
        return 0
    owner_key = hermes_home_key(Path(owner_home)) if owner_home is not None else None
    cache_lock = getattr(runner, "_agent_cache_lock", None)
    if cache_lock is not None:
        with cache_lock:
            entries = list(cache.values())
    else:
        entries = list(cache.values())

    swapped, seen = 0, set()
    for entry in entries:
        agent = entry[0] if isinstance(entry, tuple) and entry else (
            entry.get("agent") if isinstance(entry, dict) else getattr(entry, "agent", None)
        )
        if agent is None or id(agent) in seen:
            continue
        seen.add(id(agent))
        if str(getattr(agent, "provider", "") or "").strip().lower() != slug:
            continue
        if owner_key is not None:
            agent_home = getattr(agent, "_hermes_home", None)
            if agent_home is not None:
                try:
                    if hermes_home_key(Path(agent_home)) != owner_key:
                        continue
                except (OSError, TypeError, ValueError):
                    continue
        refresher = getattr(agent, method_name, None)
        if callable(refresher):
            try:
                if refresher(**kwargs):
                    swapped += 1
            except Exception:
                logger.warning("Authority live-session credential refresh failed for %s", slug, exc_info=True)
    return swapped
