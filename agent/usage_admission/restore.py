"""Usage-admission checks for restoring a session onto its primary provider."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

from agent.agent_runtime_credentials import _revert_credential_rotation as revert_credential_rotation
from agent.usage_admission import policy

logger = logging.getLogger(__name__)


def snapshot_key_came_from_pool(pool: Any, rt: dict[str, Any]) -> bool:
    """A fallback without a pool clears the live binding, but the snapshot's pool-entry provenance says
    the saved key came from a pool: reload it and re-run admission instead of bypassing a usage ceiling."""
    return pool is None and bool(str(rt.get("credential_pool_entry_id") or "").strip())


def primary_excluded_by_usage_policy(agent: Any, pool: Any, primary_provider: str, primary_model: str) -> bool:
    """True when ``primary_provider`` has configured usage ceilings, every pool entry is unavailable, and
    at least one is unavailable because of policy (not cooldown alone). Logs the reason."""
    if pool is None or not policy.get_pool_usage_limits(primary_provider):
        return False
    refresh = getattr(pool, "_refresh_usage_admission_cache", None)
    if callable(refresh):
        refresh()
    if pool.has_available(model=primary_model or None) or not policy.usage_admission_policy_denied(primary_provider):
        return False
    logger.info(
        "Primary %s is excluded by credential usage policy; staying on fallback %s/%s",
        primary_provider or "?", agent.provider, agent.model,
    )
    return True


def primary_reset_gate_blocks(agent, rt, primary_provider, primary_runtime_base_url, matches_primary, load_primary_pool):
    """Reset-aware gate: skip a guaranteed-to-fail restore while the primary pool's entries for the primary
    endpoint (the ones the rebind step re-selects) report a future reset; fails open on any error/None. Returns
    ``(blocked, prefetched_pool, prefetched)`` so the rebind step reuses the loaded pool (one auth.json read at most)."""
    prefetched_pool, prefetched = None, False
    try:
        pool = getattr(agent, "_credential_pool", None)
        if not matches_primary(pool) or snapshot_key_came_from_pool(pool, rt):
            prefetched_pool = pool = load_primary_pool()
            prefetched = True
        primary_model = str(rt.get("model") or "").strip()
        next_at = getattr(pool, "next_available_at", lambda **_kwargs: None)(model=primary_model or None, endpoint_url=primary_runtime_base_url or None)
        if next_at is not None and next_at > time.time():
            if not getattr(agent, "_restore_wait_logged", False):
                agent._restore_wait_logged = True
                logger.info(
                    "Primary %s rate-limited until %s; staying on fallback "
                    "%s/%s until the reset elapses", primary_provider or "?",
                    datetime.fromtimestamp(next_at).isoformat(timespec="seconds"), agent.provider,
                    agent.model,
                )
            return True, prefetched_pool, prefetched
        if primary_excluded_by_usage_policy(agent, pool, primary_provider, primary_model):
            return True, prefetched_pool, prefetched
    except Exception:
        logger.debug("Reset-aware restore gate failed; falling back to per-turn retry", exc_info=True)
    return False, prefetched_pool, prefetched
