"""Home-channel warning before a served profile's Nous Portal sign-in runs out (#135518).

The Portal's device-code grant dies a fixed time after a human approved it, whatever the hourly
token refreshes do, so a headless gateway reports itself healthy right up to the refused refresh
that takes it down. ``hermes auth status nous`` now knows the deadline
(``hermes_cli.auth_nous._apply_nous_grant_expiry``); this module tells the operator through the
profile's home channels, once a day inside the warning window, while ``/login`` still works.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from agent.i18n import t

logger = logging.getLogger("gateway.run")

CHECK_INTERVAL_S = 3600.0
# Per-profile record of the last day a warning reached a home channel, so a restart or the hourly
# check never repeats it the same day. Keyed by the grant: a fresh sign-in starts over.
_MARKER_NAME = "nous_grant_notice.json"


@dataclass(frozen=True)
class GrantNotice:
    profile: Optional[str]  # the ``_served_home_channel_transports`` key: None for the launch profile
    home: Path
    grant_obtained_at: str
    day: str
    message: str


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _already_sent(home: Path, grant: str, day: str) -> bool:
    try:
        seen = json.loads((home / _MARKER_NAME).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(seen, dict) and seen.get("grant_obtained_at") == grant and seen.get("day") == day


def mark_sent(notice: GrantNotice) -> None:
    from utils import atomic_json_write
    atomic_json_write(notice.home / _MARKER_NAME, {"grant_obtained_at": notice.grant_obtained_at, "day": notice.day})


def _message(status: dict[str, Any]) -> str:
    from hermes_cli.auth import _parse_iso_timestamp
    expires = _parse_iso_timestamp(status["grant_expires_at"]) or time.time()
    days = max(1, math.ceil((expires - time.time()) / 86400))
    when = datetime.fromtimestamp(expires, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    return t("gateway.nous_grant.expiring", when=when, days=days)


def _expiring_status() -> Optional[dict[str, Any]]:
    """The bound profile's local Nous status when its grant is inside the warning window and still
    usable (a quarantined grant is already dead: the sign-in path owns that message)."""
    from hermes_cli.auth_nous import get_nous_auth_status_local
    status = get_nous_auth_status_local()
    if not status.get("grant_expiring") or status.get("relogin_required") or not status.get("logged_in"):
        return None
    return status


def due_notices(runner: Any) -> list[GrantNotice]:
    """One warning per served profile whose grant is about to expire and has not been warned about
    today, each read under its own profile scope. Blocking (auth-store reads): run off the loop."""
    from gateway.run import _profile_runtime_scope
    from gateway.run_auto_resume import _profile_homes
    primary = getattr(runner, "_primary_profile_name", None) or "default"
    day = _today()
    notices: list[GrantNotice] = []
    for name, home in _profile_homes(runner):
        try:
            with _profile_runtime_scope(home, None):
                status = _expiring_status()
                if status is None or _already_sent(home, status["grant_obtained_at"], day):
                    continue
                notices.append(GrantNotice(None if name == primary else name, home,
                                           status["grant_obtained_at"], day, _message(status)))
        except Exception:  # health: allow BLE001 -- one profile's unreadable auth store must not stop the others
            logger.warning("Nous grant expiry check failed for profile %r", name, exc_info=True)
    return notices


async def send_nous_grant_notices(runner: Any) -> None:
    """Deliver each due warning to its profile's home channels, under that profile's scope. The day
    is recorded only once a channel took it, so a platform that was down gets it on a later pass."""
    import asyncio

    from gateway.run import _async_profile_runtime_scope
    from gateway.warning_notifications import present_notification
    notices = await asyncio.to_thread(due_notices, runner)
    if not notices:
        return
    targets = list(runner._served_home_channel_transports())
    for notice in notices:
        homes = [(platform, home, transport) for profile, platform, _cfg, home, transport in targets
                 if profile == notice.profile]
        if not homes:
            logger.warning("Nous Portal sign-in for profile %s is about to expire and it has no reachable "
                           "home channel to warn: %s", notice.profile or "default", notice.message)
            continue
        delivered = False
        async with _async_profile_runtime_scope(notice.home):
            for platform, home, transport in homes:
                async def send(platform=platform, home=home, transport=transport):
                    nonlocal delivered
                    delivered |= await runner._send_home_channel_message(
                        platform, home, transport, notice.message, "Nous grant expiry notice failed for %s:%s: %s")
                await present_notification(send, platform=platform)
        if delivered:
            await asyncio.to_thread(mark_sent, notice)
            logger.info("Warned %s home channel(s) that the Nous Portal sign-in for %s expires soon",
                        len(homes), notice.profile or "default")
