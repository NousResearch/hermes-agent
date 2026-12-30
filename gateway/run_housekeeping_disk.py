"""Gateway housekeeping chores that keep the data disk healthy: stale media-cache, expired-paste
and idle-scratch cleanup, settled-result compaction, the emergency reserve and the home-channel prompt
for the low-disk auto-prune decision (see ``hermes_cli/prune_advisor.py``).

A headless gateway on a small VPS is where a disk fills up, and its owner may never open the CLI,
so the question goes to each served profile's home channel; Desktop and Ink TUI viewers of local
sessions get it as a notice. It is posted at most once per
snooze window per profile: posting records the snooze, and ``/autoprune on|off`` ends it for good.
A post that reaches no home channel is tried again an hour later, then once a day, and at once
when the home channel changes.
Runs from the housekeeping thread; the send is scheduled onto the gateway loop.
"""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

_RETRY_AFTER_FAILED_POST = 3600
_RETRY_AFTER_REPEATED_FAILURE = 86400


class _Hold(NamedTuple):
    until: float
    failures: int  # undelivered posts in a row
    targets: frozenset[tuple]  # the configured home channels when it was posted


# Per home. Kept in memory, not in the snooze file: that file is what the CLI, TUI and Desktop read,
# so a failed post must not silence them, and the disk this question is about may be too full to
# take the write that would stop the retries.
_GATEWAY_HOLD: dict[str, _Hold] = {}


def housekeeping_media_caches() -> None:
    """Hourly media-cache prune (24h max age); spillover (None) keeps the session retention window."""
    from gateway.platforms.base import (
        cleanup_audio_cache, cleanup_document_cache, cleanup_image_cache, cleanup_screenshot_cache,
        cleanup_video_cache)
    from tools.results import cleanup_spillover_cache
    from terminal_backends.local import cleanup_terminal_temp_cache
    from bots.dm_delivery import cleanup_bot_dm_cache
    from bots.relay import cleanup_bot_relay_artifacts
    from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
    from gateway.run import _housekeeping_chore

    for cache_name, cleanup_fn in (
        ("Image", cleanup_image_cache), ("Document", cleanup_document_cache),
        ("Audio", cleanup_audio_cache), ("Video", cleanup_video_cache),
        ("Screenshot", cleanup_screenshot_cache), ("Spillover", cleanup_spillover_cache),
        ("Terminal temp", cleanup_terminal_temp_cache), ("Bot DM", cleanup_bot_dm_cache),
        ("Bot relay", cleanup_bot_relay_artifacts)):
        def _one(name=cache_name, fn=cleanup_fn):
            removed = fn(max_age_hours=None if fn is cleanup_spillover_cache else MEDIA_CACHE_MAX_AGE_HOURS)
            if removed:
                logger.info("%s cache cleanup: removed %d stale file(s)", name, removed)
        _housekeeping_chore(f"{cache_name} cache cleanup", _one)


def housekeeping_paste_sweep() -> None:
    """Sweep paste files past their expiry; the retention rule stays in ``hermes_cli.debug``."""
    from hermes_cli.debug import _sweep_expired_pastes
    deleted, remaining = _sweep_expired_pastes()
    if deleted:
        logger.info("Paste sweep: deleted %d expired paste(s), %d pending", deleted, remaining)


def housekeeping_settled_results() -> None:
    """Compact one bounded batch of aged settled results per store this process holds open; a read and no write
    when nothing is due."""
    from gateway.run import _housekeeping_chore
    from persistence_assembly import live_stores
    with live_stores() as stores:
        for store in stores:
            _housekeeping_chore("Settled result compaction", store.maintenance.compact_settled_results)


def housekeeping_scratch_prune(runner) -> None:
    """Hourly idle-scratch prune for every home this gateway serves.

    A process asks once per scratch root at boot, and a served profile's root is only reached
    when one of its turns resolves the scratch dir, so a gateway that stays up for days pruned
    each root at most once and most of them never. Every tick re-asks the stamped hour
    (``prune_scratch_dir_if_due``: one ``stat`` per root, the pass itself in a detached child)
    for the launch home and each served profile home, by path: this thread carries no profile
    scope, so a home resolved here would be the launch profile's for every profile.

    Only a scratch folder the home already has is asked about. Creating one here would put a
    folder, a stamp and a child process into every served home on the gateway's first tick, and
    on Windows a running pass holds a file in the home, which makes a rename or delete of that
    profile fail for as long as the pass lasts.
    """
    from gateway.run import _multiplex_profile_homes
    from hermes_constants import get_routing_process_hermes_home, prune_scratch_dir_if_due

    homes = [get_routing_process_hermes_home()]
    config = getattr(runner, "config", None)
    if getattr(config, "multiplex_profiles", False):
        homes += [Path(home) for _name, home in _multiplex_profile_homes(config)]
    for home in dict.fromkeys(homes):
        scratch = home / "cache" / "scratch"
        if scratch.is_dir() and prune_scratch_dir_if_due(scratch, running_service=True):
            logger.info("Scratch prune: started the idle pass for %s", home)


def tend_reserve() -> None:
    """Every tick: keep the emergency disk reserve (``storage_space``) at its configured size, or, on a
    disk that has filled, give it back so a gateway whose writes already fail has room to log why."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.resource_limits import configured_disk_reserve_mb
    from storage_space import ensure_reserve, release_reserve_if_full
    from storage_user_copy import reserve_release_notice

    if release_reserve_if_full():
        logger.warning("%s", reserve_release_notice())
        return
    try:
        ensure_reserve(configured_disk_reserve_mb())
    except ConfigBackendUnavailable:  # a SystemExit, which would end the housekeeping loop: keep the reserve as it is
        logger.debug("Disk reserve: config backend unavailable")


def maybe_post_auto_prune_prompt(runner, loop) -> None:
    """One housekeeping tick: post the prompt to every served profile that has a home channel, a
    low disk and no decision yet. Cheap when nothing is due (two syscalls + a YAML read per
    profile); the database estimate runs only for a profile that can actually receive it."""
    if runner is None or loop is None:
        return
    from gateway.run_shutdown import _notice_target_key
    from hermes_cli import prune_advisor
    from hermes_constants import get_routing_process_hermes_home

    # Configured home channels, not live ones: an adapter that drops and reconnects must not
    # reset the hold, while /sethome (which rewrites the config in memory) does.
    targets_by_profile: dict = {}
    for profile, platform, platform_cfg in runner._served_home_channel_configs():
        home_ch = platform_cfg.home_channel
        if home_ch and home_ch.chat_id:
            targets_by_profile.setdefault(profile, set()).add(
                _notice_target_key(platform.value, home_ch.chat_id, home_ch.thread_id))
    reachable = {profile for profile, *_rest in runner._served_home_channel_transports()}
    homes: dict = {None: get_routing_process_hermes_home()}
    homes.update(getattr(runner, "_served_profile_homes", None) or {})
    for profile, home in homes.items():
        key = str(home)
        targets = frozenset(targets_by_profile.get(profile, ()))
        hold = _GATEWAY_HOLD.get(key)
        now = time.time()
        if hold is not None and hold.targets != targets:  # a new home channel is asked at once
            hold = None
        if (hold is not None and now < hold.until) or profile not in reachable:
            continue
        advice = prune_advisor.advise(Path(home))
        if advice is None:  # nothing to ask, so the next low-disk spell starts a fresh run
            _GATEWAY_HOLD.pop(key, None)
            continue
        if _delivered(runner, profile, home, advice, loop):
            _GATEWAY_HOLD[key] = _Hold(now + prune_advisor.SNOOZE_SECONDS, 0, targets)
            with contextlib.suppress(OSError):  # a full disk: the hold above still keeps the window
                prune_advisor.snooze(Path(home))
            continue
        # A send that failed must not swallow the question: ask again, after a wait.
        failures = (hold.failures if hold is not None else 0) + 1
        wait = _RETRY_AFTER_FAILED_POST if failures == 1 else _RETRY_AFTER_REPEATED_FAILURE
        _GATEWAY_HOLD[key] = _Hold(now + wait, failures, targets)
        _log_undelivered(profile, failures)


def _delivered(runner, profile, home, advice, loop) -> bool:
    """Post on the gateway loop and wait for it; a send that raised or timed out was not delivered."""
    from agent.async_utils import safe_schedule_threadsafe
    fut = safe_schedule_threadsafe(_post(runner, profile, home, advice), loop, logger=logger,
                                   log_message="Auto-prune prompt scheduling error")
    if fut is None:
        return False
    try:
        return bool(fut.result(timeout=60))
    except Exception as exc:  # health: allow BLE001 -- any send failure is an undelivered post, retried after the hold
        fut.cancel()
        logger.debug("Auto-prune prompt send did not complete: %s", exc)
        return False


def _log_undelivered(profile, failures: int) -> None:
    whose = f" for profile {profile}" if profile else ""
    if failures == 1:
        logger.warning(
            "Low-disk auto-prune question was not delivered to any home channel%s: the bot cannot "
            "reach it, or warning notifications are off for its platform. Asking again in 1 hour, "
            "then once a day. Set a reachable home channel with /sethome, turn warning notifications "
            "on, or answer with /autoprune on|off.", whose)
    else:
        logger.info("Low-disk auto-prune question still not delivered%s (%d attempts in a row); "
                    "asking again in a day.", whose, failures)


_LOCAL_NOTIFIED: dict[str, float] = {}


async def publish_local_auto_prune_notice(authority, ref) -> None:
    """Desktop / Ink TUI sessions (``AuthorityConnection.resume``): one sticky ``notification.show``
    per profile per snooze window while the disk is low and auto-prune is undecided. The classic
    CLI asks at its own startup, so its sessions are skipped here."""
    import asyncio
    from gateway.config import Platform
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import policy_for_source
    from hermes_cli import prune_advisor
    from persistence.core.errors import AuthorityRefusal

    live = authority.sessions.get(ref.session_id)
    source = getattr(live, "source", None)
    if source is None or source.platform != Platform.LOCAL:
        return
    try:
        policy = policy_for_source(authority.runner, source)
    except AuthorityRefusal:  # policy not restored yet: this viewer gets no notice, the next one may
        return
    if policy is None or policy.source not in {"tui", "gui"}:
        return
    if (store := authority_persistence(authority)) is None:
        return  # no store to name the profile home: no notice for this viewer
    home = store.scope.profile_dir
    if not prune_advisor.notice_due(home, _LOCAL_NOTIFIED):
        return
    _LOCAL_NOTIFIED[str(home)] = time.time()  # in-flight claim: one estimate per home at a time
    advice = await asyncio.to_thread(prune_advisor.advise, home)
    # Answered (here or in another window) during the estimate: publishing would re-ask it.
    delivered = (advice is not None and prune_advisor.should_ask(home) is not None
                 and live.event_stream.publish(ref.session_id, prune_advisor.notice_payload(advice),
                                               event_type="notification.show"))
    if not delivered:
        _LOCAL_NOTIFIED.pop(str(home), None)  # nobody saw it: the next window may ask


def clear_local_auto_prune_notice(runner, source) -> None:
    """After /autoprune is answered on a local session, drop its sticky notice for that viewer."""
    from gateway.config import Platform
    from gateway.session_authorities import active_authority
    from hermes_cli.prune_advisor import NOTICE_KEY
    if getattr(source, "platform", None) != Platform.LOCAL:
        return
    authority = active_authority(runner)
    live = authority.sessions.get(source.chat_id) if authority is not None else None
    if live is not None:
        live.event_stream.publish(source.chat_id, {"key": NOTICE_KEY}, event_type="notification.clear")


async def _post(runner, profile, home, advice) -> bool:
    """Send to the profile's home channels; True when at least one send was delivered."""
    from gateway.run import _async_profile_runtime_scope
    from gateway.warning_notifications import present_notification
    from hermes_cli.prune_advisor import advice_lines

    delivered = False
    scope = _async_profile_runtime_scope(Path(home)) if profile is not None else contextlib.nullcontext()
    async with scope:
        for target_profile, platform, _cfg, home_ch, transport in list(runner._served_home_channel_transports()):
            if target_profile != profile:
                continue
            prefix = getattr(transport.adapter, "typed_command_prefix", "/") if transport.adapter else "/"
            message = "⚠ " + "\n".join(advice_lines(advice, command_prefix=prefix))
            sent: list[bool] = []

            async def _send(platform=platform, home_ch=home_ch, transport=transport, message=message):
                sent.append(await runner._send_home_channel_message(
                    platform, home_ch, transport, message, "Auto-prune prompt failed for %s:%s: %s"))

            await present_notification(_send, platform=platform)
            delivered = delivered or any(sent)
    return delivered
