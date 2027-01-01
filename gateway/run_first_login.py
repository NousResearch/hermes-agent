"""A bot whose first login fails while the gateway starts, and which logs in later.

The start does its after-login work once, for the bots connected by then. A bot still owed its first login gets
the same work from its first login by any path (:func:`after_first_login`), once and for that bot only; a later
drop and reconnect does not repeat it.
Work that is claimed only once (a /handoff its client waits for, a queued cron result, a finished-process notice)
waits for that login (:func:`awaits_first_login`), but not forever: after ``FIRST_LOGIN_WAIT_SECONDS`` it runs, and
fails, as before."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

logger = logging.getLogger("gateway.run")

FIRST_LOGIN_WAIT_SECONDS = 600.0


def note_first_login_owed(runner: Any, profile: Optional[str], platform: Any) -> None:
    """*profile* is ``None`` for the launch profile. A bot whose after-login work is done (0) stays done, and one
    that fails later in the run (a settings change, a rescan) was never late."""
    if getattr(runner, "_running", False):
        return
    runner.__dict__.setdefault("_first_login_owed", {}).setdefault((profile, platform.value), time.monotonic())


def _adapter(runner: Any, profile: Optional[str], platform: str) -> Any:
    adapters = runner.adapters if profile is None else (runner._profile_adapters or {}).get(profile) or {}
    return next((adapter for key, adapter in list(adapters.items()) if key.value == platform), None)


def awaits_first_login(runner: Any, profile: Optional[str], platform: str, *, shared: bool = True,
                       relay: bool = True) -> bool:
    """Whether a send for *profile* on *platform* would only miss a bot that has yet to log in: its own or, where
    the profile has none, the launch profile's (*shared*) or the *relay* that fronts the platform. Safe from the
    cron thread."""
    if not (owed := getattr(runner, "_first_login_owed", None)):
        return False
    profile, platform = None if profile == "default" else profile, platform.lower()
    if (adapter := _adapter(runner, profile, platform)) is not None and not adapter.send_path_degraded:
        return False
    keys = [(profile, platform)]
    own = (getattr(runner, "_profile_bot_platforms", None) or {}).get(profile) or ()
    if platform not in {key.value for key in list(own)}:
        if shared:
            keys.append((None, platform))
        if relay and owed.get((None, "relay")):
            from gateway.relay import relay_fronted_platforms
            if platform in relay_fronted_platforms():
                keys.append((None, "relay"))
    oldest = time.monotonic() - FIRST_LOGIN_WAIT_SECONDS
    return any(owed.get(key) and owed[key] > oldest for key in keys)


async def first_login_or_timeout(runner: Any, profile: Optional[str], platform: str) -> None:
    while awaits_first_login(runner, profile, platform):
        await asyncio.sleep(1)


async def waited_for_login(runner: Any, watcher: dict, platform: str) -> bool:
    """A refused finished-process follow-up: whether it was the late bot, now logged in or given up on."""
    if not getattr(runner, "_first_login_owed", None):
        return False
    from gateway.run_notifications_ownership import receiving_profile
    profile = receiving_profile(runner, await asyncio.to_thread(runner._build_process_event_source, watcher))[1]
    if not awaits_first_login(runner, profile, platform):
        return False
    await first_login_or_timeout(runner, profile, platform)
    return True


def cron_login_hold(runner: Any, profile: Optional[str]) -> dict:
    """``drain_delivery_queue`` arguments: a start with every bot logged in drains as it always did."""
    if not hasattr(runner, "_first_login_owed"):
        return {}
    from cron.scheduler_preflight import shared_route_serves
    return {"awaits_login": lambda target: awaits_first_login(
        runner, profile, target["platform"], shared=profile is not None and shared_route_serves(target))}


def handoff_requested(runner: Any, session_id: str) -> None:
    """A client asks for a /handoff here. The watcher's first look starts its 10 seconds: the start may still run."""
    runner.__dict__.setdefault("_handoff_holds", {})[session_id] = [None, False]


def handoff_waits(runner: Any, session_id: str, client_waits: bool) -> bool:
    """A client's poll: whether the handoff waits for a login. *client_waits*: it knows, and keeps waiting."""
    hold = getattr(runner, "_handoff_holds", {}).get(session_id)
    if hold and hold[1] and client_waits:
        hold[0] = time.monotonic() + 30
    return bool(hold and hold[1])


def holds_handoff(runner: Any, profile: Optional[str], handoff: Any) -> bool:
    """The watcher's side: held while the bot is late and a client that knows is still there. A handoff nobody
    waits for (an older client, Ctrl+C) is claimed as ever: it must not move the session minutes later."""
    if not (hold := getattr(runner, "_handoff_holds", {}).get(handoff.session_id)):
        return False
    now = time.monotonic()
    if hold[0] is None:
        hold[0] = now + 10  # for that client to find out about the late bot
    hold[1] = hold[0] > now and awaits_first_login(
        runner, profile, handoff.platform, shared=False, relay=profile is None)
    if not hold[1]:
        del runner._handoff_holds[handoff.session_id]
    return hold[1]


async def send_start_warnings(runner: Any, only: Any = None) -> None:
    """state.db and cron-store warnings to the home channels: the start's pass, or *only* a late bot's."""
    from cron.store_health import degraded_records
    from gateway.cron_store_notices import install_cron_store_notices, send_cron_store_notice
    if only is None:
        # The bots this pass reaches; one that cannot send yet gets the warnings from its own pass.
        runner._start_warned = [
            adapter for bots in (getattr(runner, "adapters", None), *(getattr(runner, "_profile_adapters", None) or {}).values())
            for adapter in list((bots or {}).values()) if not adapter.send_path_degraded]
        await runner._send_session_db_warning_notifications()
        install_cron_store_notices(runner, asyncio.get_running_loop())
        return
    await runner._send_session_db_warning_notifications(only=only)
    for record in degraded_records():
        await send_cron_store_notice(runner, "unwritable", record, only=only)


def after_first_login(runner: Any, profile: Optional[str], platform: Any, adapter: Any) -> None:
    """The start's after-login work, in the background, for a bot that logged in for the first time; else nothing."""
    if (getattr(runner, "_first_login_owed", None) or {}).get((profile, platform.value)):
        runner._retain_background_task(asyncio.create_task(_deliver(runner, profile, platform.value, adapter)))


async def _deliver(runner: Any, profile: Optional[str], platform: str, adapter: Any) -> None:
    """Runs once the start is past its own pass and the bot can send: a refused send spends one of a reply's few
    attempts, and a warning has no retry. A bot that drops before that is served at its next login. Resuming
    interrupted chats need not wait: it leaves a chat alone whose reply is still owed."""
    from gateway.session_native_recovery_routes import recover_after_late_connection
    while adapter.send_path_degraded or getattr(runner, "_start_warned", None) is None:
        await asyncio.sleep(0.5)
        if _adapter(runner, profile, platform) is not adapter:
            return
    if not runner._first_login_owed[profile, platform]:
        return
    runner._first_login_owed[profile, platform] = 0

    def current() -> Any:
        bot = _adapter(runner, profile, platform)
        return None if bot is None or bot.send_path_degraded else bot

    async def ready() -> Any:
        """The bot's adapter of the moment: it may reconnect between two steps."""
        until = time.monotonic() + FIRST_LOGIN_WAIT_SECONDS
        while (bot := current()) is None and time.monotonic() < until:
            await asyncio.sleep(0.5)
        return bot

    async def replies() -> None:
        while (bot := await ready()) is not None:
            await runner._redeliver_claimed_obligations(await runner._claim_pending_obligations(only=bot))
            if _adapter(runner, profile, platform) is bot:
                return  # else it was replaced, maybe before the claim; what was claimed is not claimed again

    async def warnings() -> None:
        if (bot := await ready()) is not None:
            await send_start_warnings(runner, only=bot)
    steps = [("owed replies", replies), ("queued chats", lambda: recover_after_late_connection(runner, current=current))]
    if adapter not in runner._start_warned:
        steps.append(("start warnings", warnings))
    for name, step in steps:
        try:
            await step()
        except Exception:
            logger.warning("First login of %s:%s: %s failed", profile or "default", platform, name, exc_info=True)
