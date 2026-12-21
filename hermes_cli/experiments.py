"""Opt-in experiment decisions for a signed-in person. Never use for entitlements."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Literal, TypeGuard

import httpx

from hermes_cli.auth_constants import DEFAULT_NOUS_CLIENT_ID, DEFAULT_NOUS_PORTAL_URL

_log = logging.getLogger(__name__)


def valid_experiments(keys: object) -> TypeGuard[list[str]]:
    return isinstance(keys, list) and 1 <= len(keys) <= 5 and all(
        isinstance(k, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,79}", k) for k in keys)


def _device_token() -> str | None:
    from hermes_cli.anon_auth import is_guest_state
    from hermes_cli.auth import AuthError, get_provider_auth_state, resolve_nous_access_token
    from hermes_cli.auth_nous import _nous_portal_base_url

    def current_token() -> str | None:
        state = get_provider_auth_state("nous")
        if not state or is_guest_state(state) or state.get("client_id") != DEFAULT_NOUS_CLIENT_ID:
            return None
        portal = state.get("portal_base_url") or DEFAULT_NOUS_PORTAL_URL
        if not isinstance(portal, str) or portal.rstrip("/") != DEFAULT_NOUS_PORTAL_URL:
            return None
        if _nous_portal_base_url(state) != DEFAULT_NOUS_PORTAL_URL:
            return None
        return state.get("access_token")

    try:
        if not current_token():
            return None
        token = resolve_nous_access_token(timeout_seconds=3)
        # The resolver can return a memoised token across a login change.
        return token if token == current_token() else None
    except (AuthError, OSError, ValueError, httpx.HTTPError):
        return None


async def evaluate_experiments(
    experiments: list[str], *, surface: Literal["cli", "desktop", "webapp"] = "cli",
    viewer_token: str | None = None,
) -> dict[str, str]:
    """Call at the decision, never for prefetch. A Webapp must never borrow local credentials."""
    if not valid_experiments(experiments):
        return {}
    variants = dict.fromkeys(experiments, "control")
    payload: dict[str, object] = {"experiments": list(variants)}
    if surface != "webapp":
        payload["surface"] = surface
    try:
        async with asyncio.timeout(4.5):
            token = viewer_token if surface == "webapp" else await asyncio.to_thread(_device_token)
            if not token:
                return variants
            async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
                response = await client.post(
                    f"{DEFAULT_NOUS_PORTAL_URL}/api/oauth/experiments/evaluate",
                    headers={"Authorization": f"Bearer {token}"}, json=payload)
            result = response.json() if response.status_code == 200 else None
            values = result.get("variants") if isinstance(result, dict) else None
            if isinstance(values, dict):
                for key in variants:
                    value = values.get(key)
                    if isinstance(value, str) and value:
                        variants[key] = value
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
        _log.warning("Experiment evaluation unavailable; serving control")
    return variants
