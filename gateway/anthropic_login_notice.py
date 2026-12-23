"""Home-channel warning when a served profile's Anthropic OAuth login is getting old (#146091).

Anthropic ends the refresh grant of a Claude-subscription OAuth login a few weeks after sign-in and
does not publish or promise the lifetime, so a headless gateway cannot warn about a date. It can
warn about age: once the oldest Hermes-owned Anthropic login is ``auth.oauth_warn_after_days`` days
old (default 21), each served profile hears it on its home channels, once a day, while a re-login
still works. A profile with no recorded sign-in time (a login from before Hermes tracked them) gets
no warning until it signs in again — a guessed date could announce the wrong deadline.

The daily marker follows the Nous Portal notice (``gateway/nous_grant_notice.py``): keyed by the
sign-in time, so a restart or the next hourly pass never repeats it to the same channel, and a
channel that was down gets it on a later pass that day.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from hermes_cli.config_backend import ConfigBackendUnavailable

logger = logging.getLogger("gateway.run")

CHECK_INTERVAL_S = 3600.0
_MARKER_NAME = "anthropic_login_notice.json"


@dataclass(frozen=True)
class LoginNotice:
    profile: Optional[str]  # the ``_served_home_channel_transports`` key: None for the launch profile
    home: Path
    login_obtained_at: str
    day: str
    message: str
    delivered: frozenset  # home-channel targets already warned today about this login


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _target(platform, home) -> str:
    return f"{platform.value}:{home.chat_id}:{home.thread_id or ''}"


def _deliveries(home: Path, day: str) -> dict[str, list[str]]:
    try:
        seen = json.loads((home / _MARKER_NAME).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(seen, dict) or seen.get("day") != day:
        return {}
    deliveries = seen.get("by_login")
    if isinstance(deliveries, dict):
        return {key: values for key, values in deliveries.items() if isinstance(values, list)}
    # The previous marker tracked only the most recent login.
    login, delivered = seen.get("login_obtained_at"), seen.get("delivered")
    return {login: delivered} if isinstance(login, str) and isinstance(delivered, list) else {}


def mark_sent(notice: LoginNotice, delivered: set) -> None:
    from utils import atomic_json_write
    deliveries = _deliveries(notice.home, notice.day)
    deliveries[notice.login_obtained_at] = sorted(delivered)
    atomic_json_write(notice.home / _MARKER_NAME, {"day": notice.day, "by_login": deliveries})


def due_notices(runner: Any) -> list[LoginNotice]:
    """One warning per served profile whose oldest owned Anthropic login is past the warn age, each
    read under its own profile scope. Blocking (credential-store reads): run off the loop."""
    from gateway.run import _profile_runtime_scope
    from gateway.run_auto_resume import _profile_homes
    from hermes_cli.anthropic_login_age import gateway_warn_after_days, notice_message, oldest_login

    primary = getattr(runner, "_primary_profile_name", None) or "default"
    day = _today()
    notices: list[LoginNotice] = []
    for name, home in _profile_homes(runner):
        try:
            with _profile_runtime_scope(home, None):
                login = oldest_login()
                if login is None or login.age_seconds is None:
                    continue
                if login.age_seconds < gateway_warn_after_days() * 86400:
                    continue
                obtained_at = str(login.obtained_at)
                delivered = _deliveries(home, day).get(obtained_at, [])
                notices.append(LoginNotice(
                    None if name == primary else name, home, obtained_at, day, notice_message(login),
                    frozenset(str(target) for target in delivered)))
        except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- one profile's unreadable store must not stop the others
            logger.warning("Anthropic login-age check failed for profile %r", name, exc_info=True)
    return notices


async def send_anthropic_login_notices(runner: Any) -> None:
    """Deliver each due warning to its profile's home channels, under that profile's scope. Each channel
    is recorded only once it took the message, so one that was down gets it on a later pass that day."""
    import asyncio

    notices = await asyncio.to_thread(due_notices, runner)
    if not notices:
        return
    targets = list(runner._served_home_channel_transports())
    for notice in notices:
        try:
            await _deliver(runner, notice, targets)
        except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- one profile's failed delivery or marker write must not skip the rest
            logger.warning("Anthropic login-age notice failed for profile %s", notice.profile or "default", exc_info=True)


async def _deliver(runner: Any, notice: LoginNotice, targets: list) -> None:
    """Send *notice* to each of its profile's home channels not yet warned today; record who took it."""
    import asyncio

    from gateway.run import _async_profile_runtime_scope
    from gateway.warning_notifications import present_notification
    homes = [(platform, home, transport) for profile, platform, _cfg, home, transport in targets
             if profile == notice.profile]
    if not homes:
        logger.warning("Anthropic login for profile %s is getting old and it has no reachable home "
                       "channel to warn: %s", notice.profile or "default", notice.message)
        return
    owed = [(platform, home, transport) for platform, home, transport in homes
            if _target(platform, home) not in notice.delivered]
    if not owed:
        return
    delivered = set(notice.delivered)
    async with _async_profile_runtime_scope(notice.home):
        for platform, home, transport in owed:
            async def send(platform=platform, home=home, transport=transport):
                if await runner._send_home_channel_message(
                        platform, home, transport, notice.message, "Anthropic login-age notice failed for %s:%s: %s"):
                    delivered.add(_target(platform, home))
            await present_notification(send, platform=platform)
    if delivered != notice.delivered:
        await asyncio.to_thread(mark_sent, notice, delivered)
        logger.info("Warned %d home channel(s) that the Anthropic login for %s is getting old",
                    len(delivered - notice.delivered), notice.profile or "default")
