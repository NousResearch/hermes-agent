"""How old this profile's Anthropic OAuth logins are, and when to warn about them (#146091).

Anthropic ends the refresh grant of a Claude-subscription OAuth login a few weeks after the sign-in
that created it, and does not publish or promise the lifetime. Hermes therefore cannot predict the
day a login dies, but it can record when the login happened (the credential pool's
``login_obtained_at``, written once at sign-in and carried forward untouched by a refresh) and say
how old it is. This module is the one reader behind ``hermes auth status anthropic``, ``hermes
doctor`` and the gateway's home-channel warning.

A login recorded before Hermes tracked sign-in times has no ``login_obtained_at``: its age is
unknown, not guessed from the token's expiry, and no warning fires for it until the next sign-in.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Optional

logger = logging.getLogger("hermes_cli.anthropic_login_age")

# Warn once the oldest owned login reaches this age. Anthropic's observed lifetime is ~4 weeks, so
# 21 days leaves about a week to re-login by hand or through the bot; `auth.oauth_warn_after_days`
# overrides it.
DEFAULT_WARN_AFTER_DAYS = 21
WARN_AFTER_DAYS_KEY = "oauth_warn_after_days"
CONFIG_PATH = f"auth.{WARN_AFTER_DAYS_KEY}"


@dataclass(frozen=True)
class AnthropicLogin:
    """One Hermes-owned Anthropic OAuth login and the sign-in time recorded for it."""

    source: str
    obtained_at: Optional[str]  # ISO-8601; None for a login that predates login-age tracking

    @property
    def age_seconds(self) -> Optional[float]:
        from hermes_cli.auth import _parse_iso_timestamp

        stamp = _parse_iso_timestamp(self.obtained_at)
        return None if stamp is None else max(0.0, time.time() - stamp)

    @property
    def age_days(self) -> Optional[int]:
        age = self.age_seconds
        return None if age is None else int(age // 86400)


def _owned_logins() -> list[AnthropicLogin]:
    """This profile's Hermes-owned Anthropic OAuth logins, oldest-recorded first.

    A borrowed ``claude_code`` login is refreshed by its owner and carries no Hermes sign-in record,
    so only ``*hermes_pkce`` rows (``manual:hermes_pkce`` from ``hermes auth add`` and the seeded
    ``hermes_pkce`` copy of ``.anthropic_oauth.json``) are ours to age. Read-only: ``load_pool``
    observes the pool and never leases or refreshes a token.
    """
    from agent.credential_pool import AUTH_TYPE_OAUTH, load_pool

    try:
        pool = load_pool("anthropic")
        entries = pool.entries() if pool and pool.has_credentials() else []
    except Exception:  # health: allow BLE001 -- an unreadable pool must not break status, doctor or housekeeping
        logger.warning("Could not read the Anthropic credential pool", exc_info=True)
        return []
    logins = [
        AnthropicLogin(str(entry.source or ""), entry.login_obtained_at)
        for entry in entries
        if entry.auth_type == AUTH_TYPE_OAUTH and str(entry.source or "").endswith("hermes_pkce")
    ]
    return sorted(logins, key=lambda login: login.obtained_at or "", reverse=True)


def oldest_login() -> Optional[AnthropicLogin]:
    """The owned login with the earliest recorded sign-in (the one that dies first), or None."""
    known = [login for login in _owned_logins() if login.age_seconds is not None]
    return max(known, key=lambda login: login.age_seconds) if known else None


def login_age_lines(config: Optional[dict[str, Any]] = None) -> list[str]:
    """Display lines shared by ``hermes auth status`` and ``hermes doctor``; empty with no owned login."""
    logins = _owned_logins()
    if not logins:
        return []
    known = [login for login in logins if login.age_days is not None]
    if not known:
        return ["unknown age — this sign-in predates login-age tracking; the next "
                "`hermes auth add anthropic --type oauth` records it"]
    oldest = max(known, key=lambda login: login.age_seconds or 0.0)
    days = oldest.age_days or 0
    lines = [f"{days} days old (signed in {oldest.obtained_at})"]
    unknown = len(logins) - len(known)
    if unknown:
        lines.append(f"{unknown} more Anthropic OAuth login(s) with no recorded sign-in time (age unknown)")
    if days >= warn_after_days(config):
        lines.append("renew before it fails with `Refresh token expired` by running "
                     "`hermes auth add anthropic --type oauth`; Anthropic does not publish the exact lifetime")
    return lines


def warn_after_days(config: Optional[dict[str, Any]] = None) -> int:
    """``auth.oauth_warn_after_days``; a missing or unusable value keeps the default."""
    value: Any = None
    if isinstance(config, dict):
        auth_cfg = config.get("auth")
        if isinstance(auth_cfg, dict):
            value = auth_cfg.get(WARN_AFTER_DAYS_KEY)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_WARN_AFTER_DAYS
    days = int(value)
    return days if days >= 1 else DEFAULT_WARN_AFTER_DAYS


def gateway_warn_after_days() -> int:
    """The gateway's effective value: user YAML plus the managed overlay, no CLI defaults merged in."""
    try:
        from hermes_cli.config_effective import load_user_config_effective

        return warn_after_days(load_user_config_effective())
    except Exception:  # health: allow BLE001 -- a config read failure must not stop the housekeeping pass
        logger.warning("Could not read %s", CONFIG_PATH, exc_info=True)
        return DEFAULT_WARN_AFTER_DAYS


def notice_message(login: AnthropicLogin) -> str:
    """The home-channel warning text for an aging login (age in days, never a made-up deadline)."""
    from agent.i18n import t
    from hermes_cli.auth import _parse_iso_timestamp

    stamp = _parse_iso_timestamp(login.obtained_at) or time.time()
    days = login.age_days or 0
    when = datetime.fromtimestamp(stamp, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    return t("gateway.anthropic_login.aging", days=f"{days} day" if days == 1 else f"{days} days", when=when)
