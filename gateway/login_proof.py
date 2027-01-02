"""Login proof classification: which identity names a gateway-proven person login.

One place decides whether a server-minted identity mapping (``user_id``,
``provider``, ``issuer``) or a subject string names a proven person login that
may carry an RBAC login subject ``auth:v1:[provider,issuer,user]``. Every other
kind (deployment token, internal child, peer label, display identity, invalid)
never yields a login subject and is refused by the policy core with one WARN.

No role, toolset or surface decision lives here (I2), no config key (I4) and no
principal or host-owner identity (I5). Generic by design: subject, role,
toolset and surface stay the shared permission model of
``gateway.toolset_access``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Mapping, Optional

__all__ = [
    "LoginProof",
    "classify_login_subject",
    "person_login_provider",
    "proof_from_identity",
    "proven_login_subject",
    "verify_login_credential",
    "verify_ws_ticket",
]

#: Interactive sign-ins bundled with the host; a registered provider with
#: ``interactive_login`` counts as one too (:func:`person_login_provider`).
OIDC_PROVIDERS = frozenset({"self-hosted", "nous"})
BASIC_PROVIDERS = frozenset({"basic"})
#: Providers that never name a person login: a deployment credential, the
#: server's own child, a loopback/OS peer or a display-only client.
NON_PERSON_PROVIDERS = frozenset({
    "session-token", "loopback", "local", "server-internal", "bot-desktop",
})
PEER_USER_PREFIXES = ("uid:", "sid:", "local:")
DISPLAY_USER_PREFIX = "display:"


@dataclass(frozen=True)
class LoginProof:
    """Classification of one server-minted identity (or subject string).

    ``unavailable`` marks a verification whose identity provider could not be reached
    (e.g. JWKS outage): the caller refuses fail-closed with a 503-style signal instead of
    treating the credential as merely wrong.
    """

    kind: str
    provider: str = ""
    issuer: str = ""
    user: str = ""
    subject: Optional[str] = None
    verified: bool = False
    unavailable: bool = False


def person_login_provider(provider: str) -> bool:
    """True when *provider* is a registered interactive person-login provider.

    Bundled interactive providers (``self-hosted``, ``nous``, ``basic``) answer
    True directly; any other registered session provider counts when its
    ``interactive_login`` flag is truthy and it is not a non-person provider.
    The registry import is lazy; any failure counts as False (fail closed).
    """
    if not isinstance(provider, str) or not provider.strip():
        return False
    if provider in NON_PERSON_PROVIDERS:
        return False
    if provider in OIDC_PROVIDERS or provider in BASIC_PROVIDERS:
        return True
    try:
        from hermes_cli.dashboard_auth.registry import list_session_entries
        for entry in list_session_entries():
            if entry.name == provider:
                return bool(getattr(entry.provider, "interactive_login", False))
    except Exception:  # health: allow BLE001 -- an unreadable registry never grants a login
        return False
    return False


def proof_from_identity(identity: Mapping | None) -> LoginProof:
    """Classify a server-minted ``{user_id, provider, issuer}`` identity mapping.

    Only a proven person login (OIDC or basic) carries a canonical subject. A
    deployment token, internal child, peer label or display identity never does,
    and a missing or unverifiable identity is ``invalid`` (fail closed).
    """
    if not isinstance(identity, Mapping):
        return LoginProof(kind="invalid")
    user = identity.get("user_id")
    provider = identity.get("provider")
    issuer = identity.get("issuer")
    if not isinstance(user, str) or not user.strip():
        return LoginProof(kind="invalid")
    if not isinstance(provider, str) or not provider.strip():
        return LoginProof(kind="invalid", user=user)
    if issuer is None:
        issuer = ""
    elif not isinstance(issuer, str):
        return LoginProof(kind="invalid", provider=provider, user=user)
    if not (provider in NON_PERSON_PROVIDERS or person_login_provider(provider)):
        return LoginProof(kind="invalid", provider=provider, issuer=issuer, user=user)
    if user.startswith(PEER_USER_PREFIXES):
        return LoginProof(kind="peer", provider=provider, issuer=issuer, user=user)
    if provider == "bot-desktop" or user.startswith(DISPLAY_USER_PREFIX):
        return LoginProof(kind="display", provider=provider, issuer=issuer, user=user)
    if provider == "session-token":
        return LoginProof(kind="deployment", provider=provider, issuer=issuer, user=user)
    if provider in {"loopback", "local"}:
        return LoginProof(kind="peer", provider=provider, issuer=issuer, user=user)
    if provider == "server-internal":
        return LoginProof(kind="internal", provider=provider, issuer=issuer, user=user)
    if provider in BASIC_PROVIDERS:
        kind = "basic"
    elif person_login_provider(provider):
        kind = "oidc"
    else:
        return LoginProof(kind="invalid", provider=provider, issuer=issuer, user=user)
    from gateway.session_identity import authenticated_subject
    from gateway.toolset_access import validate_subject_id

    subject = authenticated_subject({"user_id": user, "provider": provider, "issuer": issuer})
    if not validate_subject_id("tui", subject):
        return LoginProof(kind="invalid", provider=provider, issuer=issuer, user=user)
    return LoginProof(kind=kind, provider=provider, issuer=issuer, user=user,
                      subject=subject, verified=True)


def proven_login_subject(identity: Mapping | None) -> Optional[str]:
    """Canonical login subject of *identity* only when it is a proven person login."""
    proof = proof_from_identity(identity)
    return proof.subject if proof.verified else None


def _peer_label_format(value: str) -> bool:
    """``uid:<n>`` (POSIX) or ``sid:<sid>`` (Windows): a kernel-verified peer label."""
    prefix, separator, rest = value.partition(":")
    if not separator or prefix not in {"uid", "sid"} or not rest:
        return False
    return all(ch.isprintable() and not ch.isspace() for ch in rest)


def classify_login_subject(subject: Any) -> str:
    """Classify a subject string from a ticket, grant or forward.

    Returns ``"login"`` for a canonical ``auth:v1`` of a person-login provider,
    ``"deployment"`` for a canonical ``auth:v1`` of any other provider,
    ``"peer"`` for a local OS subject, a ``uid:``/``sid:`` peer label or the
    legacy ``desktop`` literal, and ``"invalid"`` for everything else.
    """
    from gateway.session_identity import parse_authenticated_subject
    from gateway.toolset_access import AUTH_SUBJECT_PREFIX, LOCAL_SUBJECT_PREFIX, validate_subject_id

    if not isinstance(subject, str) or not subject:
        return "invalid"
    if subject.startswith(AUTH_SUBJECT_PREFIX):
        parts = parse_authenticated_subject(subject)
        if parts is None or not validate_subject_id("tui", subject):
            return "invalid"
        return "login" if person_login_provider(parts[0]) else "deployment"
    if subject.startswith(LOCAL_SUBJECT_PREFIX):
        return "peer" if validate_subject_id("local", subject) else "invalid"
    if subject == "desktop":
        return "peer"
    if _peer_label_format(subject):
        return "peer"
    return "invalid"


#: Bundled dashboard-auth providers, built lazily from config/env when the in-process
#: registry is empty: (provider name, module path, provider class).
_CONFIGURED_PROVIDER_SPECS = (
    ("self-hosted", "plugins.dashboard_auth.self_hosted", "SelfHostedOIDCProvider"),
    ("nous", "plugins.dashboard_auth.nous", "NousDashboardAuthProvider"),
    ("basic", "plugins.dashboard_auth.basic", "BasicAuthProvider"),
    ("session-token", "plugins.dashboard_auth.session_token", "SessionTokenProvider"),
)


def _configured_providers() -> list[tuple[str, Any]]:
    """Build the configured bundled dashboard-auth providers from config/env, lazily.

    Each provider's own settings resolver supplies the constructor kwargs, so the
    JWT/JWKS, HMAC and constant-time-compare semantics stay in the provider. A provider
    that is not configured or whose config is broken is skipped (fail closed; never
    instantiated with guessed secrets). ``ConfigBackendUnavailable`` is a ``SystemExit``,
    so it is caught explicitly: an unreadable config backend skips every provider instead
    of terminating the caller's loop.
    """
    from hermes_cli.config_backend import ConfigBackendUnavailable

    providers: list[tuple[str, Any]] = []
    for name, module_path, class_name in _CONFIGURED_PROVIDER_SPECS:
        try:
            module = importlib.import_module(module_path)
            kwargs = module._settings()
            provider = getattr(module, class_name)(**kwargs)
        except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- unconfigured/broken provider is skipped, fail closed
            continue
        providers.append((name, provider))
    return providers


def _session_providers(provider: str | None) -> list[tuple[str, Any]]:
    """The session providers to verify against: registry first, else the configured stack.

    ``provider`` only narrows that set: an unknown or non-string name selects nothing (fail
    closed) and never reaches a provider the process did not already configure.
    """
    if provider is not None and (not isinstance(provider, str) or not provider):
        return []
    entries: list[tuple[str, Any]] = []
    try:
        from hermes_cli.dashboard_auth.registry import list_session_entries
        entries = [(entry.name, entry.provider) for entry in list_session_entries()]
    except Exception:  # health: allow BLE001 -- an unreadable registry falls back to config
        entries = []
    if not entries:
        entries = _configured_providers()
    if provider is not None:
        entries = [entry for entry in entries if entry[0] == provider]
    return entries


def verify_login_credential(*, credential: str, provider: str | None = None) -> LoginProof:
    """Verify a presented login credential through the configured provider stack.

    Always delegates to ``provider.verify_session(access_token=...)``; the JWT/JWKS, HMAC
    and constant-time semantics are never re-implemented here. A valid OIDC/basic login
    proves ``oidc``/``basic`` with its canonical subject; the deployment session token
    classifies as ``deployment`` and never carries a subject (the provider's own constant
    time compare decides); anything unproven or unattributable is ``invalid``.

    A provider outage (``ProviderError``, e.g. JWKS unreachable) fails closed: with no
    other provider proving the credential the result is ``invalid`` with
    ``unavailable=True`` so the caller can answer 503. The proof names the registry key of
    the provider that verified the credential, never a label the session claims for itself.
    """
    from hermes_cli.dashboard_auth.base import ProviderError

    if not isinstance(credential, str) or not credential:
        return LoginProof(kind="invalid")
    token = credential
    unavailable = False
    for name, impl in _session_providers(provider):
        try:
            session = impl.verify_session(access_token=token)
        except ProviderError:
            unavailable = True
            continue
        except Exception:  # health: allow BLE001 -- a failing provider never proves a login
            continue
        if session is None:
            continue
        return proof_from_identity({
            "user_id": getattr(session, "user_id", None),
            "provider": name,
            "issuer": getattr(session, "issuer", "") or "",
        })
    return LoginProof(kind="invalid", unavailable=unavailable)


def verify_ws_ticket(ticket: str) -> LoginProof:
    """Re-verify a one-use 30 s WS ticket by consuming it; an invalid one proves nothing."""
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket

    if not isinstance(ticket, str) or not ticket:
        return LoginProof(kind="invalid")
    try:
        info = consume_ticket(ticket)
    except TicketInvalid:
        return LoginProof(kind="invalid")
    return proof_from_identity(info)
