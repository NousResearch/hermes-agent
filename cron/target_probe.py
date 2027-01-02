"""Create/update-time reachability check for explicit cron ``platform:chat_id`` targets."""

import asyncio
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.async_utils import safe_schedule_threadsafe

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SECS = 5  # for the whole save, however many targets it names
_MAX_LISTED_CHATS = 10


@dataclass
class _Lookups:
    """What one save has asked the platforms. Only time spent waiting for them counts, not the
    plugin loading that resolving a first target can trigger."""
    wait_left: float
    asked: set[tuple[str, str]] = field(default_factory=set)


def unreachable_target_error(*delivers: Optional[str], origin: Optional[dict] = None) -> Optional[str]:
    """Error naming the first explicit target in *delivers* (one save's ``deliver`` and
    ``failure_deliver``) that delivery could not reach (#168980), else None. *origin* is the job's:
    a chat-only target on the origin chat is delivered to the origin's topic.

    Only a definitive answer refuses: the platform's, or the gateway's when no route gives this
    profile the shared bot's chat. No gateway in this process, a disconnected adapter, a timeout or an
    unrecognized error all pass: the job is stored and delivery decides at fire time. Topics are not
    checked, because Telegram has no call that looks one up."""
    # Without a gateway in this process there is no live bot to ask; importing it would only cost time.
    if not any(delivers) or "gateway.run" not in sys.modules:
        return None
    from gateway.outbound.senders import SharedBotTargetRefused

    job = {"id": "new", "origin": origin}
    lookups = _Lookups(_PROBE_TIMEOUT_SECS)
    for part in (raw.strip() for deliver in delivers if deliver for raw in deliver.split(",")):
        if ":" not in part:
            continue  # local / origin / all / bare platform: resolved from config at fire time
        try:
            error = _target_error(part, job, lookups)
        except SharedBotTargetRefused as refused:
            return f"delivery target '{part}' is not available to this profile, so no run could deliver there. {refused}"
        except Exception:
            logger.debug("Reachability probe for cron target '%s' failed", part, exc_info=True)
            continue
        if error:
            return error
    return None


def _target_error(part: str, job: dict, lookups: _Lookups) -> Optional[str]:
    """The refusal for *part* when the platform says its chat is unreachable, else None. A chat already
    asked about is not looked up again; ``_live_adapter`` raises when the profile may not use the chat."""
    from cron.scheduler_delivery import _resolve_single_delivery_target
    from gateway.config import Platform
    from gateway.outbound.senders import _live_adapter
    from gateway.platforms.base import classify_send_error, is_chat_level_not_found

    target = _resolve_single_delivery_target(job, part)
    if not target or target.get("_resolved_from") != "explicit":
        return None  # bot-chat / room / inbox tokens have no platform chat to look up
    platform, chat_id = target["platform"].lower(), str(target["chat_id"])
    runner, adapter = _live_adapter(Platform(platform), chat_id, target["thread_id"])
    if adapter is None or (platform, chat_id) in lookups.asked:
        return None
    lookups.asked.add((platform, chat_id))
    info = _chat_info(adapter, chat_id, getattr(runner, "_gateway_loop", None), lookups)
    # Adapters report a failed lookup in ``error`` instead of raising.
    error = str(info.get("error") or "") if isinstance(info, dict) else ""
    if is_chat_level_not_found(error_text=error) or classify_send_error(None, error) == "forbidden":
        return _unreachable_message(part, platform, chat_id, error)
    return None


def _chat_info(adapter: Any, chat_id: str, loop: Optional[asyncio.AbstractEventLoop], lookups: _Lookups) -> Any:
    """``adapter.get_chat_info`` run on the gateway loop that owns the client; None when it cannot be
    awaited or the save has no wait left."""
    if loop is None or not loop.is_running() or asyncio._get_running_loop() is loop:
        return None  # waiting on the loop from its own thread would deadlock
    if lookups.wait_left <= 0:
        return None
    future = safe_schedule_threadsafe(adapter.get_chat_info(chat_id), loop, logger=logger)
    if future is None:
        return None
    started = time.monotonic()
    try:
        return future.result(timeout=lookups.wait_left)
    finally:
        # A timeout used up the wait, even when a coarse clock measures slightly less.
        lookups.wait_left = lookups.wait_left - (time.monotonic() - started) if future.done() else 0
        future.cancel()


def _unreachable_message(part: str, platform: str, chat_id: str, reason: str) -> str:
    from gateway.channel_directory import load_directory

    # A topic's entry is ``chat_id:thread_id``: the whole chat is unreachable, so its topics go too.
    chats = [c for c in load_directory().get("platforms", {}).get(platform, [])
             if c.get("id") and not f"{c['id']}:".startswith(f"{chat_id}:")]
    known = ", ".join(f"{platform}:{c['id']} ({c.get('name') or 'unnamed'})" for c in chats[:_MAX_LISTED_CHATS])
    return (
        f"delivery target '{part}' is unreachable: {platform} answered '{reason}', so no run could deliver "
        "there. Use 'origin' for the conversation that creates the job"
        + (f", or a chat from this bot's earlier conversations (not checked now): {known}." if known else "."))
