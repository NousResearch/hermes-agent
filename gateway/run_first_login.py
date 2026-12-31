"""A bot whose first login fails while the gateway starts, and which logs in later.

The start does its after-login work once, for the bots connected by then. A bot still owed its first login gets
the same work from its reconnect (:func:`after_first_login`), once; a later drop and reconnect does not repeat it.
Work that is claimed only once (a /handoff, a queued cron result, a finished-process notice) waits for that login
(:func:`awaits_first_login`), but not forever: after ``FIRST_LOGIN_WAIT_SECONDS`` it runs, and fails, as before."""

from __future__ import annotations

import asyncio
import logging
import time
from functools import partial
from typing import Any, Optional

logger = logging.getLogger("gateway.run")

FIRST_LOGIN_WAIT_SECONDS = 600.0


def note_first_login_owed(runner: Any, profile: Optional[str], platform: Any) -> None:
    """*profile* is ``None`` for the launch profile. A bot whose after-login work is done (0) stays done."""
    runner.__dict__.setdefault("_first_login_owed", {}).setdefault((profile, platform.value), time.monotonic())


def _adapter(runner: Any, profile: Optional[str], platform: str) -> Any:
    adapters = runner.adapters if profile is None else (runner._profile_adapters or {}).get(profile) or {}
    return next((adapter for key, adapter in list(adapters.items()) if key.value == platform), None)


def awaits_first_login(runner: Any, profile: Optional[str], platform: str) -> bool:
    """Whether a send for *profile* on *platform* would only miss a bot that has yet to log in: its own, or
    the launch profile's (shared bot, Relay). Safe from the cron thread."""
    if not (owed := getattr(runner, "_first_login_owed", None)):
        return False
    profile = None if profile == "default" else profile
    if (adapter := _adapter(runner, profile, platform)) is not None and not adapter.send_path_degraded:
        return False
    oldest = time.monotonic() - FIRST_LOGIN_WAIT_SECONDS
    return any(owed.get(key) and owed[key] > oldest for key in (
        (profile, platform), (None, platform), (None, "relay")))


async def first_login_or_timeout(runner: Any, profile: Optional[str], platform: str) -> None:
    while awaits_first_login(runner, profile, platform):
        await asyncio.sleep(1)


def cron_login_hold(runner: Any, profile: Optional[str]) -> dict:
    """``drain_delivery_queue`` arguments: a start with every bot logged in drains as it always did."""
    return {"awaits_login": partial(awaits_first_login, runner, profile)} if hasattr(runner, "_first_login_owed") else {}


async def send_start_warnings(runner: Any, only: Any = None) -> None:
    """state.db and cron-store warnings to the home channels: the start's pass, or *only* a late bot's."""
    from cron.store_health import degraded_records
    from gateway.cron_store_notices import install_cron_store_notices, send_cron_store_notice
    if only is None:
        runner._start_warned = True
        await runner._send_session_db_warning_notifications()
        install_cron_store_notices(runner, asyncio.get_running_loop())
        return
    await runner._send_session_db_warning_notifications(only=only)
    for record in degraded_records():
        await send_cron_store_notice(runner, "unwritable", record, only=only)


def after_first_login(runner: Any, profile: Optional[str], platform: Any, adapter: Any) -> None:
    """The start's after-login work, in the background, for a bot that logged in for the first time; else nothing."""
    if (getattr(runner, "_first_login_owed", None) or {}).get((profile, platform.value)):
        warn = getattr(runner, "_start_warned", False)  # else the start's own pass is still to come and reaches it
        runner._retain_background_task(asyncio.create_task(_deliver(runner, profile, platform.value, adapter, warn)))


async def _deliver(runner: Any, profile: Optional[str], platform: str, adapter: Any, warn: bool) -> None:
    """Runs once the start is past its own pass and the bot can send: a refused send spends one of a reply's few
    attempts, and a warning has no retry. A bot that drops before that is served at its next login. Resuming
    interrupted chats need not wait: it leaves a chat alone whose reply is still owed."""
    from gateway.session_native_recovery_routes import recover_after_late_connection
    while adapter.send_path_degraded or not getattr(runner, "_start_warned", False):
        await asyncio.sleep(0.5)
        if _adapter(runner, profile, platform) is not adapter:
            return
    if not runner._first_login_owed[profile, platform]:
        return
    runner._first_login_owed[profile, platform] = 0
    await runner._redeliver_claimed_obligations(await runner._claim_pending_obligations())
    await recover_after_late_connection(runner)
    if warn:
        await send_start_warnings(runner, only=adapter)
