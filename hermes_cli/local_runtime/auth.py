"""Auth-header contract for endpoints Hermes supervises (the managed llama.cpp runtime).

Upstream llama-server strips a ``Bearer `` prefix from the ``Authorization`` header before
comparing it to the configured key (``tools/server/server-http.cpp``,
``middleware_validate_api_key``); the pinned build shipped with Hermes' local runtime predates
that strip and compares the whole header value, so an OpenAI-SDK client — whose built-in auth
header is always ``Authorization: Bearer <key>`` — is rejected with 401 "Invalid API Key" on
every route of the supervised server (#161684). The raw key value is accepted by both builds,
so requests Hermes itself resolved to the supervised runtime send the key bare. Endpoints a
user configured by hand (an explicit base_url or a named custom provider) keep the SDK default.
"""

from __future__ import annotations

from typing import Any, Mapping

# Placeholders resolvers hand back when a route has no key: they must never ride an
# Authorization header (the bedrock adapter treats the same sentinels as IAM placeholders,
# not bearer tokens).
_PLACEHOLDER_KEYS = frozenset({"no-key-required", "aws-sdk"})

_MISSING = object()


def usable_header_key(api_key: Any) -> str:
    """*api_key* as an Authorization header value: a non-empty, single-line, non-placeholder
    string, else ``""``."""
    if not isinstance(api_key, str):
        return ""
    key = api_key.strip()
    if not key or key in _PLACEHOLDER_KEYS or "\r" in key or "\n" in key:
        return ""
    return key


def _is_supervised_base(base_url: str) -> bool:
    """True when *base_url* is the server this process's runtime state points at.

    Same question as ``growth.is_managed_endpoint`` but tolerant of the ``/v1`` suffix: the
    resolver hands runtime routes the state's base_url, while a user's ``model.base_url`` may
    enter without it.
    """

    def _norm(url: str) -> str:
        return str(url or "").strip().rstrip("/").removesuffix("/v1")

    try:
        from hermes_cli.local_runtime.endpoint import _state_endpoint

        state = _state_endpoint()
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False
    if not state:
        return False
    base = _norm(base_url)
    return bool(base) and base == _norm(str(state.get("base_url", "")))


def supervised_runtime_auth(api_key: Any, base_url: Any,
                            existing: Mapping[str, str] | None = None) -> dict[str, str]:
    """Raw-key Authorization headers for the supervised runtime; ``{}`` otherwise.

    ``{}`` when the endpoint is not the supervised server, the key is not usable, or
    *existing* headers already wire an Authorization header — a caller-configured header
    always wins.
    """
    key = usable_header_key(api_key)
    if not key:
        return {}
    if existing and any(str(k).lower() == "authorization" for k in existing):
        return {}
    if not _is_supervised_base(str(base_url or "")):
        return {}
    return {"Authorization": key}


def install_supervised_runtime_auth(client_kwargs: dict, api_key: Any = _MISSING,
                                    base_url: Any = _MISSING) -> None:
    """Wire an OpenAI-wire client builder's kwargs (``default_headers``) to send the raw key at
    the supervised runtime: the SDK merges client ``default_headers`` OVER its built-in
    ``Authorization: Bearer <api_key>`` auth header. Builders that keep the credential outside
    ``client_kwargs`` (named parameters) pass ``api_key``/``base_url`` explicitly. A
    caller-configured Authorization header wins; a non-supervised endpoint is untouched."""
    if api_key is _MISSING:
        api_key = client_kwargs.get("api_key")
    if base_url is _MISSING:
        base_url = client_kwargs.get("base_url")
    headers = supervised_runtime_auth(api_key, str(base_url or ""),
                                      client_kwargs.get("default_headers"))
    if headers:
        client_kwargs["default_headers"] = {**(client_kwargs.get("default_headers") or {}), **headers}


def managed_auth_headers(api_key: Any) -> dict[str, str]:
    """Authorization headers for Hermes' own router calls (``/props``, ``/slots``, the SSE
    model watcher): the raw key, matching both the pinned build's whole-value comparison and
    upstream's Bearer-strip. Keys that are not usable keep the legacy form so a degenerate
    state reads as the same 401 it does today."""
    key = usable_header_key(api_key)
    return {"Authorization": key or f"Bearer {api_key}"}
