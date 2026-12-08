"""HTTP routes for memory-provider OAuth connect, mounted by ``web_server``."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from hermes_cli.web_routers._common import config_scoped_to_thread

router = APIRouter(prefix="/api/memory/providers")


def _resolve_flow(provider: str):
    """Return a provider's ``oauth_flow`` module (bundled or user-dir copy), or raise 404."""
    if not provider.isidentifier():
        raise HTTPException(status_code=404, detail=f"unknown memory provider {provider!r}")
    from plugins.memory import import_provider_module

    try:
        return import_provider_module(provider, "oauth_flow")
    except ImportError:
        raise HTTPException(status_code=404, detail=f"{provider} does not support OAuth connect")


# Both routes run the flow in the profile's home AND secret scope, off the event loop, like the
# provider config routes beside them. Home alone left ``get_secret`` unscoped, which fails closed on
# a host serving several profiles: a flow reading a credential (Honcho's host) answered 500 (#147035).


@router.post("/{provider}/oauth/start")
async def start_memory_oauth(provider: str, profile: Optional[str] = None):
    """Begin a provider's zero-CLI OAuth flow (browser + loopback listener); returns immediately, poll status."""
    try:
        # The flow resolves its config path eagerly inside this scope; its worker thread outlives it.
        return await config_scoped_to_thread(
            profile, lambda: _resolve_flow(provider).start_loopback_flow_background())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start {provider} OAuth: {exc}")


@router.get("/{provider}/oauth/status")
async def memory_oauth_status(provider: str, profile: Optional[str] = None):
    """Poll a provider's OAuth flow: idle | pending | connected | error."""
    try:
        return await config_scoped_to_thread(profile, lambda: _resolve_flow(provider).get_flow_status())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read {provider} OAuth status: {exc}")
