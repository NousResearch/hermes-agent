"""Canonical ``SessionAuthority`` live-session OAuth credential refresh helper."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _owner_is_default_root(owner_key: str) -> bool:
    from hermes_constants import get_default_hermes_root, hermes_home_key

    try:
        return hermes_home_key(get_default_hermes_root()) == owner_key
    except (OSError, RuntimeError, ValueError):
        return False


def _home_inherits_provider(home: Path, owner_key: str, provider: Optional[str]) -> bool:
    if not provider or not _owner_is_default_root(owner_key):
        return False
    from hermes_cli.login_inheritance import profile_inherits_login

    return profile_inherits_login(home, provider)


def _authority_matches_home(authority: Any, owner_home: Optional[Path], provider: Optional[str] = None) -> bool:
    if owner_home is None:
        return True
    auth_profile = getattr(authority, "profile_id", None)
    if not isinstance(auth_profile, str) or not auth_profile.strip():
        return False
    from hermes_constants import get_default_hermes_root, hermes_home_key, profile_name_for_home

    raw = auth_profile.strip()
    owner_path = Path(owner_home)
    owner_key = hermes_home_key(owner_path)
    if "/" in raw or "\\" in raw or Path(raw).is_absolute():
        authority_home = Path(raw)
        return hermes_home_key(authority_home) == owner_key or _home_inherits_provider(
            authority_home, owner_key, provider
        )
    if (raw or "default") == ((profile_name_for_home(owner_path) or "").strip() or "default"):
        return True
    return _home_inherits_provider(Path(get_default_hermes_root()) / "profiles" / raw, owner_key, provider)


def _authority_profile_home(authority: Any) -> Optional[Path]:
    raw = getattr(authority, "profile_id", None)
    if not isinstance(raw, str) or not raw.strip():
        return None
    from hermes_constants import get_default_hermes_root

    raw = raw.strip()
    if "/" in raw or "\\" in raw or Path(raw).is_absolute():
        return Path(raw)
    return Path(get_default_hermes_root()) if raw == "default" else Path(get_default_hermes_root()) / "profiles" / raw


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
    if not _authority_matches_home(authority, owner_home, provider):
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
    authority_home = _authority_profile_home(authority)
    with (bind_profile_scope(authority_home) if authority_home is not None else nullcontext()):
        for entry in entries:
            agent = _first_agent(entry)
            if agent is not None and id(agent) not in seen:
                seen.add(id(agent))
                if refresh_single_agent_credentials(agent, slug, method_name, kwargs):
                    swapped += 1
    return swapped
