"""Helpers for reporting Vercel Sandbox authentication state."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Optional

from hermes_cli.gateway_multiplex_mode import default_gateway_multiplexes
from hermes_cli.profiles import profiles_to_serve
from hermes_constants import get_default_hermes_root, get_hermes_home, hermes_home_key
from hermes_yaml import YAMLError
from terminal_backends.vercel_sandbox import RoutedCredentialsMissing, multiplexed_gateway_credentials

_TOKEN_TUPLE_VARS = ("VERCEL_TOKEN", "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID")
_GATEWAY_NOTE = ("note: the multi-profile gateway serves this profile and ignores VERCEL_OIDC_TOKEN; it needs "
                 "VERCEL_TOKEN, VERCEL_PROJECT_ID and VERCEL_TEAM_ID in this profile's .env or secret source "
                 "(the default profile's may also come from the gateway's own environment)")


@dataclass(frozen=True)
class VercelAuthStatus:
    ok: bool
    label: str
    detail_lines: tuple[str, ...]
    # The multi-profile gateway serves this profile and the backend would refuse its credentials there.
    gateway_refuses: bool = False
    # Why it cannot be told whether the multi-profile gateway serves this profile ("" when it can).
    gateway_unknown: str = ""


def _gateway_missing_token_vars() -> Optional[tuple[str, ...]]:
    """The triple names the backend's routed create finds unset for this profile when the default profile's
    multi-profile gateway serves it (``()`` when it finds all three), or ``None`` when that gateway does not
    serve it (single-profile, or a profile ``profiles_to_serve`` leaves out: ``gateway.standalone: true``,
    parked, or run elsewhere by a plugin) and the session's own resolution applies.
    Raises the default ``config.yaml``'s read or parse error."""
    home = get_hermes_home()
    key = hermes_home_key(home)
    if not any(hermes_home_key(served) == key for _name, served in profiles_to_serve(True)):
        return None
    if not default_gateway_multiplexes():
        return None
    try:
        multiplexed_gateway_credentials(home)
    except RoutedCredentialsMissing as exc:
        return exc.missing
    return ()


def _session_auth() -> VercelAuthStatus:
    """What a single-profile session's SDK resolution finds in this process's env."""
    present_token_vars = tuple(name for name in _TOKEN_TUPLE_VARS if os.getenv(name))
    missing_token_vars = tuple(name for name in _TOKEN_TUPLE_VARS if not os.getenv(name))

    if os.getenv("VERCEL_OIDC_TOKEN"):
        details = [
            "mode: OIDC",
            "active env: VERCEL_OIDC_TOKEN",
            "note: OIDC tokens are development-only; use access-token auth for deployments and long-running processes",
        ]
        if present_token_vars:
            details.append(f"also present: {', '.join(present_token_vars)}")
        return VercelAuthStatus(True, "OIDC token via VERCEL_OIDC_TOKEN", tuple(details))

    if not missing_token_vars:
        return VercelAuthStatus(
            True,
            "access token + project/team via VERCEL_TOKEN, VERCEL_PROJECT_ID, VERCEL_TEAM_ID",
            ("mode: access token", "active env: VERCEL_TOKEN, VERCEL_PROJECT_ID, VERCEL_TEAM_ID"),
        )

    if present_token_vars:
        return VercelAuthStatus(
            False,
            f"partial access-token auth (missing {', '.join(missing_token_vars)})",
            (
                "mode: incomplete access token",
                f"present env: {', '.join(present_token_vars)}",
                f"missing env: {', '.join(missing_token_vars)}",
                "recommended: set VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID together",
            ),
        )

    return VercelAuthStatus(
        False,
        "not configured",
        ("recommended: set VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID",
         "development-only alternative: set VERCEL_OIDC_TOKEN"),
    )


def describe_vercel_auth() -> VercelAuthStatus:
    """Return Vercel auth status without exposing secret values: the session's own resolution, and, when the
    default profile's multi-profile gateway serves this profile, the backend's routed verdict for it."""
    session = _session_auth()
    try:
        gateway_missing = _gateway_missing_token_vars()
    except (OSError, UnicodeError, YAMLError) as exc:  # a broken default config.yaml must not abort doctor/status
        reason = f"{get_default_hermes_root() / 'config.yaml'} cannot be read ({type(exc).__name__})"
        return replace(session, gateway_unknown=reason, detail_lines=session.detail_lines + (
            f"warning: cannot tell whether the multi-profile gateway serves this profile: {reason}",))
    if gateway_missing is None:
        return session
    details = session.detail_lines + (_GATEWAY_NOTE,)
    if gateway_missing:
        return VercelAuthStatus(False, f"the multi-profile gateway refuses it (missing {', '.join(gateway_missing)} "
                                       "in this profile's .env or secret source)", details, gateway_refuses=True)
    if session.label.startswith("OIDC"):
        return VercelAuthStatus(True, "OIDC token for CLI sessions; the multi-profile gateway uses "
                                      "VERCEL_TOKEN, VERCEL_PROJECT_ID, VERCEL_TEAM_ID", details)
    return replace(session, detail_lines=details)
