"""Report the age of this profile's Anthropic OAuth logins (#146091).

Anthropic does not publish a grant lifetime. The sign-in time survives
refreshes, and a login created before tracking began has an unknown age.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Optional

from hermes_cli.config_defaults_auth import AUTH_DEFAULTS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnthropicLogin:
    """A recorded sign-in, or an older login with no timestamp."""

    obtained_at: Optional[str]

    @property
    def age_seconds(self) -> Optional[float]:
        from hermes_cli.auth import _parse_iso_timestamp

        stamp = _parse_iso_timestamp(self.obtained_at)
        return None if stamp is None else max(0.0, time.time() - stamp)

    @property
    def age_days(self) -> Optional[int]:
        age = self.age_seconds
        return None if age is None else int(age // 86400)


def _singleton_login(rows: list[Any]) -> Optional[AnthropicLogin]:
    """Use the local sign-in file even before the next pool load reconciles its row."""
    from agent.anthropic_credentials import _get_hermes_oauth_file, read_hermes_oauth_credentials
    from agent.credential_pool import STATUS_DEAD
    from agent.credential_pool.seeding import anthropic_api_key_only
    from hermes_cli.auth import is_provider_explicitly_configured, is_source_suppressed

    if not _get_hermes_oauth_file().is_file() or not is_provider_explicitly_configured("anthropic"):
        return None
    if anthropic_api_key_only() or is_source_suppressed("anthropic", "hermes_pkce"):
        return None
    current = read_hermes_oauth_credentials()
    if not current:
        return None
    expires = current.get("expiresAt")
    if isinstance(expires, (int, float)) and expires <= time.time() * 1000 and not current.get("refreshToken"):
        return None
    for row in rows:
        if (isinstance(row, dict) and row.get("source") == "hermes_pkce"
                and row.get("access_token") == current.get("accessToken") and row.get("last_status") == STATUS_DEAD):
            return None
    return AnthropicLogin(current.get("loginObtainedAt"))


def _owned_logins() -> list[AnthropicLogin]:
    """Only notify the owner. Loading the live pool could heal or borrow a root login."""
    from hermes_cli.web_server_oauth import _is_hermes_owned_anthropic_login, own_credential_pool

    try:
        rows = own_credential_pool("anthropic")
        singleton = _singleton_login(rows)
    except OSError:
        logger.warning("Could not read the Anthropic login age", exc_info=True)
        return []
    logins = [
        AnthropicLogin(row.get("login_obtained_at"))
        for row in rows
        if _is_hermes_owned_anthropic_login(row) and row.get("source") == "manual:hermes_pkce"
    ]
    if singleton is not None:
        logins.append(singleton)
    return logins


def oldest_login(logins: Optional[list[AnthropicLogin]] = None) -> Optional[AnthropicLogin]:
    """Return the oldest dated login for the CLI, doctor and gateway."""
    if logins is None:
        logins = _owned_logins()
    known = (login for login in logins if login.age_seconds is not None)
    return max(known, key=lambda login: login.age_seconds or 0.0, default=None)


def _renew_command() -> str:
    from agent.turn_failure_copy import auth_add_command

    return auth_add_command("anthropic", auth_type="oauth")


def login_age_lines(config: Optional[dict[str, Any]] = None) -> list[str]:
    """Display lines shared by ``hermes auth status`` and ``hermes doctor``."""
    logins = _owned_logins()
    if not logins:
        return []
    oldest = oldest_login(logins)
    if oldest is None:
        return [f"unknown age — the next `{_renew_command()}` records the sign-in time"]
    days = oldest.age_days or 0
    lines = [f"{days} days old (signed in {oldest.obtained_at})"]
    unknown = sum(login.age_seconds is None for login in logins)
    if unknown:
        lines.append(f"{unknown} more Anthropic OAuth login(s) with no recorded sign-in time (age unknown)")
    if days >= warn_after_days(config):
        lines.append(f"Run `{_renew_command()}` to renew before `Refresh token expired`. "
                     "Anthropic does not publish the exact lifetime.")
    return lines


def warn_after_days(config: Optional[dict[str, Any]] = None) -> int:
    """Fall back to the configured default for an unusable warning threshold."""
    auth = config.get("auth") if isinstance(config, dict) else None
    value = auth.get("oauth_warn_after_days") if isinstance(auth, dict) else None
    if isinstance(value, float) and math.isfinite(value):
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return int(AUTH_DEFAULTS["oauth_warn_after_days"])


def gateway_warn_after_days() -> int:
    """Read the managed overlay and the served profile's settings."""
    from hermes_cli.config_effective import load_user_config_effective

    return warn_after_days(load_user_config_effective(backup=False))


def notice_message(login: AnthropicLogin) -> str:
    """Format the warning inside the owning profile scope."""
    from agent.i18n import t
    from hermes_cli.auth import _parse_iso_timestamp

    stamp = _parse_iso_timestamp(login.obtained_at)
    if stamp is None:
        raise ValueError("Missing sign-in time")
    days = login.age_days or 0
    when = datetime.fromtimestamp(stamp, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    return t("gateway.anthropic_login.aging", days=f"{days} day" if days == 1 else f"{days} days",
             when=when, command=_renew_command())
