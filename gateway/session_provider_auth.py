"""Canonical ``SessionAuthority`` live-session OAuth credential refresh helper."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _norm_profile_id(value: object) -> str:
    text = str(value or "").strip()
    return text if text else "default"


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
    return _norm_profile_id(raw) == _norm_profile_id(profile_name_for_home(owner_path))


def _authority_owned_cache_keys(authority: Any, runner: Any) -> set[str]:
    sessions = getattr(authority, "sessions", None)
    if not isinstance(sessions, dict) or not sessions:
        return set()
    from gateway.session_detached import running_key

    keys: set[str] = set()
    for sid, live in list(sessions.items()):
        keys.add(str(sid))
        route = getattr(live, "route", None)
        if route is not None:
            try:
                keys.add(running_key(runner, route, sid))
            except Exception:
                logger.debug("Could not resolve running_key for session %s", sid, exc_info=True)
    return keys


def refresh_single_agent_credentials(
    agent: Any,
    provider: str,
    method_name: str,
    kwargs: dict[str, Any],
) -> bool:
    """Invoke *method_name* on *agent* while preserving the session's chosen account."""
    slug = (provider or "").strip().lower()
    if str(getattr(agent, "provider", "") or "").strip().lower() != slug:
        return False
    refresher = getattr(agent, method_name, None)
    if not callable(refresher):
        return False
    call_kwargs = dict(kwargs)
    if slug == "nous":
        current_key = str(getattr(agent, "api_key", "") or "").strip()
        if current_key:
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
    authority: Any,
    provider: str,
    method_name: str,
    kwargs: dict[str, Any],
    *,
    owner_home: Optional[Path] = None,
) -> int:
    """Refresh cached OAuth clients strictly for resident agents owned by *(authority, owner_home)*."""
    if not _authority_matches_home(authority, owner_home):
        return 0

    slug = (provider or "").strip().lower()
    runner = getattr(authority, "runner", None)
    cache = getattr(runner, "_agent_cache", None) if runner is not None else None
    if not isinstance(cache, dict):
        return 0

    owned_keys = _authority_owned_cache_keys(authority, runner)
    if not owned_keys:
        return 0

    cache_lock = getattr(runner, "_agent_cache_lock", None)
    if cache_lock is not None:
        with cache_lock:
            entries = [cache[k] for k in owned_keys if k in cache]
    else:
        entries = [cache[k] for k in owned_keys if k in cache]

    if not entries:
        return 0

    from agent.runtime_scope import bind_profile_scope

    scope_ctx = bind_profile_scope(owner_home) if owner_home is not None else nullcontext()
    swapped, seen = 0, set()
    with scope_ctx:
        for entry in entries:
            agent = entry[0] if isinstance(entry, tuple) and entry else (
                entry.get("agent") if isinstance(entry, dict) else getattr(entry, "agent", None)
            )
            if agent is None or id(agent) in seen:
                continue
            seen.add(id(agent))
            if refresh_single_agent_credentials(agent, slug, method_name, kwargs):
                swapped += 1
    return swapped
