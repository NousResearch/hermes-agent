"""Managed llama.cpp endpoint for auxiliary and fallback client resolution.

A bare ``llamacpp`` / ``llama.cpp`` / ``llama-cpp`` alias (no base_url, no configured provider of
that name) means "the local server Hermes manages for this profile" — exactly what the main ladder
resolves in ``hermes_cli.runtime_provider_custom._resolve_llamacpp_runtime``. With no server
running the answer is "unavailable", never the generic custom/API-key discovery: that handed the
local model slug to whatever cloud provider held a key (#119227) or to the primary's own endpoint.

A credential the caller bound to the alias is forwarded to detection, which presents it only to a
port that asks for one (#164751) — so a protected server resolves instead of being reported absent.
"""

from __future__ import annotations

import contextvars
from typing import Any, Optional, Tuple

from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

# (alias, base_url, key_rejected) of the last alias resolution that hit an auth-walled endpoint.
# Per-context, cleared on every successful resolution, and read immediately afterwards by the
# auxiliary ladder to explain the failure — a 401 is not a llama.cpp fingerprint, so the error must
# say "authentication required", never "no server is running".
_AUTH_REQUIRED: contextvars.ContextVar[tuple[str, str, bool] | None] = contextvars.ContextVar(
    "llamacpp_auth_required", default=None)


def local_alias_unavailable_reason(provider: Optional[str]) -> str:
    """Clause naming an auth-walled local endpoint, or ``""`` when that is not the failure."""
    alias = (provider or "").strip().lower()
    hit = _AUTH_REQUIRED.get()
    if not hit or hit[0] != alias:
        return ""
    _, base_url, rejected = hit
    detail = "rejected the configured API key" if rejected else "requires an API key"
    return f"The endpoint at {base_url} {detail}."


def bare_llamacpp_endpoint(provider: Optional[str], base_url: Optional[str],
                           api_key: Any) -> Optional[tuple[str, Any]]:
    """``(base_url, api_key)`` of the profile's local llama.cpp server for a bare alias.

    ``base_url`` is ``""`` when nothing is serving. ``None`` when the request is not a bare alias:
    an explicit base_url or a configured provider entry under the alias name resolves as before.
    Read on every call so a restarted server's new port/key is picked up.

    ``api_key`` may be a callable (the ladder resolves keys lazily); it is only *offered* here —
    detection decides whether the server ever sees it.
    """
    alias = (provider or "").strip().lower()
    if alias not in LLAMACPP_ALIASES or base_url:
        return None
    from hermes_cli.config import load_config
    from hermes_cli.local_runtime.endpoint import LocalRuntimeAuthRequired, resolve_llamacpp_endpoint
    from hermes_cli.runtime_provider import _get_named_custom_provider
    if _get_named_custom_provider(alias):
        return None
    bound = api_key() if callable(api_key) else api_key
    bound = str(bound).strip() if bound else ""
    try:
        endpoint = resolve_llamacpp_endpoint(config=load_config(), api_key=bound or None) or {}
    except LocalRuntimeAuthRequired as exc:
        _AUTH_REQUIRED.set((alias, exc.base_url, exc.key_rejected))
        return ("", api_key)
    _AUTH_REQUIRED.set(None)
    return (str(endpoint.get("base_url") or "").strip(),
            api_key or endpoint.get("api_key") or "no-key-required")
