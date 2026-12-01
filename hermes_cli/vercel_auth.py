"""Helpers for reporting Vercel Sandbox authentication state."""

from __future__ import annotations

import os
from dataclasses import dataclass

from hermes_cli.gateway_multiplex_mode import default_gateway_multiplexes

_TOKEN_TUPLE_VARS = ("VERCEL_TOKEN", "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID")


@dataclass(frozen=True)
class VercelAuthStatus:
    ok: bool
    label: str
    detail_lines: tuple[str, ...]
    # The multi-profile gateway refuses this profile's auth (OIDC without the full token triple).
    gateway_refuses: bool = False


def describe_vercel_auth() -> VercelAuthStatus:
    """Return Vercel auth status without exposing secret values."""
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
        if not default_gateway_multiplexes():
            return VercelAuthStatus(True, "OIDC token via VERCEL_OIDC_TOKEN", tuple(details))
        # The multi-profile gateway routes every profile's sandboxes and never uses OIDC for them.
        details.append("note: the gateway serves several profiles and ignores OIDC; it needs "
                       "VERCEL_TOKEN, VERCEL_PROJECT_ID and VERCEL_TEAM_ID in this profile")
        if not missing_token_vars:
            return VercelAuthStatus(True, "OIDC token for CLI sessions; the multi-profile gateway uses "
                                          "VERCEL_TOKEN, VERCEL_PROJECT_ID, VERCEL_TEAM_ID", tuple(details))
        return VercelAuthStatus(False, f"OIDC token only; the multi-profile gateway refuses it "
                                       f"(missing {', '.join(missing_token_vars)})", tuple(details),
                                gateway_refuses=True)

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
