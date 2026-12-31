"""Canonical ``SessionAuthority`` live-session OAuth credential refresh helper."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _authority_matches_home(authority: Any, owner_home: Optional[Path]) -> bool:
    if owner_home is None:
        return True
    auth_profile = getattr(authority, "profile_id", None)
    if not isinstance(auth_profile, str) or not auth_profile.strip():
        return False
    from hermes_constants import hermes_home_key, profile_name_for_home

    raw = auth_profile.strip()
    owner_path = Path(owner_home)
    if "/" in raw or "\\" in raw or Path(raw).is_absolute():
        return hermes_home_key(Path(raw)) == hermes_home_key(owner_path)
    return (raw or "default") == ((profile_name_for_home(owner_path) or "").strip() or "default")


def refresh_single_agent_credentials(agent: Any, provider: str, method_name: str, kwargs: dict[str, Any]) -> bool:
    """Invoke *method_name* on *agent* while preserving the session's chosen account."""
    slug = (provider or "").strip().lower()
    if str(getattr(agent, "provider", "") or "").strip().lower() != slug:
        return False
    refresher = getattr(agent, method_name, None)
    if not callable(refresher):
        return False
    call_kwargs = dict(kwargs)
    if slug == "nous":
        if current_key := str(getattr(agent, "api_key", "") or "").strip():
            from hermes_cli.auth_constants import _decode_jwt_claims

            sub = _decode_jwt_claims(current_key).get("sub")
            if not sub:
                return False
            call_kwargs["require_account"] = str(sub)
    try:
        return bool(refresher(**call_kwargs))
    except Exception:
        logger.warning("Authority live-session credential refresh failed for %s", slug, exc_info=True)
        return False


def refresh_authority_provider_credentials(
    authority: Any, provider: str, method_name: str, kwargs: dict[str, Any], *, owner_home: Optional[Path] = None
) -> int:
    """Refresh cached OAuth clients strictly for resident agents owned by *(authority, owner_home)*."""
    if not _authority_matches_home(authority, owner_home):
        return 0
    runner = getattr(authority, "runner", None)
    cache = getattr(runner, "_agent_cache", None) if runner is not None else None
    sessions = getattr(authority, "sessions", None)
    if not isinstance(cache, dict) or not isinstance(sessions, dict) or not sessions:
        return 0

    from agent.runtime_scope import bind_profile_scope
    from gateway.run_agent_cache import _first_agent
    from gateway.session_detached import running_key

    owned_keys: set[str] = set()
    for sid, live in list(sessions.items()):
        owned_keys.add(str(sid))
        if (route := getattr(live, "route", None)) is not None:
            owned_keys.add(str(route))
            try:
                owned_keys.add(running_key(runner, route, sid))
            except Exception:
                logger.debug("Could not resolve running_key for session %s", sid, exc_info=True)

    with (getattr(runner, "_agent_cache_lock", None) or nullcontext()):
        entries = [cache[k] for k in owned_keys if k in cache]
    if not entries:
        return 0

    slug, swapped, seen = (provider or "").strip().lower(), 0, set()
    with (bind_profile_scope(owner_home) if owner_home is not None else nullcontext()):
        for entry in entries:
            agent = _first_agent(entry)
            if agent is not None and id(agent) not in seen:
                seen.add(id(agent))
                if refresh_single_agent_credentials(agent, slug, method_name, kwargs):
                    swapped += 1
    return swapped
