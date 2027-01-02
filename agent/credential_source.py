"""Name a callable API key's credential source without calling it.

A callable ``api_key`` mints a bearer on first use (Entra ID, Vertex OAuth, a custom provider's
``key_cmd``, MiniMax OAuth). Display paths (``/config``, the agent's key banner) must say which
kind it is, but calling it would mint a token just to mask it. Each builder tags the callable it
returns with a source; display reads the tag through one source-to-label table. An untagged
callable gets a neutral label, never another vendor's name.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, TypeVar

ENTRA_ID = "entra-id"
VERTEX_OAUTH = "vertex-oauth"
KEY_CMD = "key-cmd"
MINIMAX_OAUTH = "minimax-oauth"

# Attribute read with getattr only: reading it never invokes the callable.
SOURCE_ATTR = "hermes_credential_source"
# Stable credential identity read the same way (``CommandTokenSource.cache_identity``, ``endpoint_memo_key``).
IDENTITY_ATTR = "cache_identity"

# Credential source -> i18n key. Both display surfaces resolve labels here.
SOURCE_LABEL_KEYS = {
    ENTRA_ID: "cli.config.microsoft_entra_id",
    VERTEX_OAUTH: "cli.config.google_vertex_oauth",
    KEY_CMD: "cli.config.key_cmd_token",
    MINIMAX_OAUTH: "cli.config.minimax_oauth",
}
UNKNOWN_LABEL_KEY = "cli.config.token_provider"

_F = TypeVar("_F", bound=Callable[..., Any])


def tag_credential_source(provider: _F, source: str, *, identity: Optional[str] = None) -> _F:
    """Record *source* on *provider* and return it (a no-op for objects that refuse attributes). *identity*, when
    given, becomes its ``cache_identity``: the stable account it mints for, which callers compare without calling it."""
    try:
        setattr(provider, SOURCE_ATTR, source)
        if identity is not None:
            setattr(provider, IDENTITY_ATTR, identity)
    except (AttributeError, TypeError):
        pass
    return provider


def credential_source(key: Any) -> Optional[str]:
    """The source tag of a callable key, or None (string keys and untagged callables)."""
    if isinstance(key, str) or not callable(key):
        return None
    source = getattr(key, SOURCE_ATTR, None)
    return source if isinstance(source, str) else None


def credential_label(key: Any) -> Optional[str]:
    """Translated label for a callable key's source (neutral when untagged); None for a non-callable."""
    if isinstance(key, str) or not callable(key):
        return None
    from agent.i18n import t

    return t(SOURCE_LABEL_KEYS.get(credential_source(key) or "", UNKNOWN_LABEL_KEY))


def key_banner(key: Any, label: str, warn_missing: bool = False) -> Optional[str]:
    """Masked credential line. A callable ``key`` (Entra ID, Vertex OAuth, key_cmd, ...) is labelled
    by its tagged source and never invoked. Keys ≤ 12 chars (incl. "dummy-key") are not shown."""
    if source_label := credential_label(key):
        return f"🔑 Using credentials: {source_label}"
    if isinstance(key, str) and len(key) > 12:
        from agent.redact import mask_secret

        return f"🔑 Using {label}: {mask_secret(key)}"
    return "⚠️  Warning: API key appears invalid or missing" if warn_missing else None


def anthropic_auth_method_lines(key: Any) -> list[str]:
    """How a rejected Anthropic key was obtained, and the first thing to check, for the 401 help."""
    source = credential_source(key)
    if source == ENTRA_ID:
        # Azure Foundry Entra ID: JWT minted per-request by an httpx hook; 401 = Azure
        # rejected it (RBAC, az login, IMDS).
        return ["   Auth method: Microsoft Entra ID (httpx event hook)",
                "   Run `hermes doctor` for credential-chain diagnostics, or",
                "   `az login` if your developer session expired."]
    label = credential_label(key)
    if label is not None:  # Callable key minted at request time: name its source, never mask it.
        check = ["   Run the configured `key_cmd` manually and verify the token it prints."] if source == KEY_CMD else []
        return [f"   Auth method: {label}", *check]
    from agent.anthropic_credentials import _is_oauth_token
    from agent.redact import mask_secret

    method = "Bearer (OAuth/setup-token)" if _is_oauth_token(key) else "x-api-key (API key)"
    if not isinstance(key, str) or len(key) <= 12:
        shown = "   Token: (empty or short)"
    elif key.startswith("sk-ant-"):  # the first 12 characters only name the kind of token: ``sk-ant-api03``
        shown = f"   Token prefix: {key[:12]}..."
    else:
        shown = f"   Token: {mask_secret(key)}"
    return [f"   Auth method: {method}", shown]
