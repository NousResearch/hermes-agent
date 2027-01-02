"""Read-only credential_pool lookups for provider model discovery.

A provider key added through ``hermes auth`` / the desktop credential pool lives in
``auth.json`` and is never exported into the process environment. Model discovery
(``/v1/models`` probes behind the ``/model`` picker) must still see it: a restricted
key — e.g. a Vercel AI Gateway Token Pass key, whose ``/v1/models`` answers with only
the subscription's featured models — otherwise falls back to the static catalog.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def pool_api_key_for_catalog(provider: str) -> tuple[str, str]:
    """``(api_key, base_url)`` from the provider's API-key credential_pool entry, or ``("", "")``.

    Only ``api_key`` rows qualify (an OAuth row's token is not a Bearer API key), mirroring
    ``anthropic_pool_catalog_credentials``. The first qualifying entry is read; the pool's
    rotation and health bookkeeping is left untouched.
    """
    try:
        from agent.credential_pool import AUTH_TYPE_API_KEY
        from hermes_cli.auth import read_credential_pool

        for entry in read_credential_pool(provider):
            if not isinstance(entry, dict) or entry.get("auth_type") != AUTH_TYPE_API_KEY:
                continue
            token = str(entry.get("access_token") or "").strip()
            if token:
                return token, str(entry.get("base_url") or entry.get("inference_base_url") or "").strip()
    except Exception:  # health: allow BLE001 -- a corrupt auth store must not break the picker; logged
        logger.warning("credential_pool read for %s model discovery failed", provider, exc_info=True)
    return "", ""


def anthropic_pool_catalog_credentials() -> tuple[str, str]:
    """Read-only API-key pool credential for Anthropic model discovery
    (``resolve_anthropic_token()`` ignores ``api_key`` pool entries — its runtime contract
    is OAuth-oriented)."""
    try:
        from agent.credential_pool import AUTH_TYPE_API_KEY
        from hermes_cli.auth import read_credential_pool

        for entry in read_credential_pool("anthropic"):
            if not isinstance(entry, dict) or entry.get("auth_type") != AUTH_TYPE_API_KEY:
                continue
            token = str(entry.get("access_token") or "").strip()
            if token:
                return token, str(entry.get("base_url") or entry.get("inference_base_url") or "").strip()
    except Exception:  # health: allow BLE001 -- a corrupt auth store must not break the picker; logged
        logger.warning("credential_pool read for anthropic model discovery failed", exc_info=True)
    return "", ""
