"""Create/update-time reachability check for explicit cron ``platform:chat_id`` targets."""

import asyncio
import logging
import sys
from typing import Any, Optional

from agent.async_utils import safe_schedule_threadsafe

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SECS = 5
_MAX_LISTED_CHATS = 10


def unreachable_target_error(deliver: Optional[str]) -> Optional[str]:
    """Error naming the first explicit target in *deliver* that the live bot reports it cannot reach
    (#168980), else None.

    Only a definitive platform answer refuses. No gateway in this process, a disconnected adapter, a
    timeout or an unrecognized error all pass: the job is stored and delivery decides at fire time.
    Topics are not checked, because Telegram has no call that looks one up."""
    # Without a gateway in this process there is no live bot to ask; importing it would only cost time.
    if not deliver or "gateway.run" not in sys.modules:
        return None
    for part in (raw.strip() for raw in deliver.split(",")):
        if ":" not in part:
            continue  # local / origin / all / bare platform: resolved from config at fire time
        try:
            reason = _refusal_reason(part)
        except Exception:
            logger.debug("Reachability probe for cron target '%s' failed", part, exc_info=True)
            continue
        if reason:
            return _unreachable_message(part, reason)
    return None


def _refusal_reason(part: str) -> Optional[str]:
    """The platform's own words when it says *part*'s chat is unreachable, else None."""
    from cron.scheduler_delivery import _resolve_single_delivery_target
    from gateway.config import Platform
    from gateway.outbound.senders import _live_adapter
    from gateway.platforms.base import classify_send_error, is_chat_level_not_found

    target = _resolve_single_delivery_target({"id": "new"}, part)
    if not target or target.get("_resolved_from") != "explicit":
        return None  # bot-chat / room / inbox tokens have no platform chat to look up
    runner, adapter = _live_adapter(Platform(target["platform"].lower()), target["chat_id"], target["thread_id"])
    if adapter is None:
        return None
    info = _chat_info(adapter, str(target["chat_id"]), getattr(runner, "_gateway_loop", None))
    # Adapters report a failed lookup in ``error`` instead of raising.
    error = str(info.get("error") or "") if isinstance(info, dict) else ""
    if is_chat_level_not_found(error_text=error) or classify_send_error(None, error) == "forbidden":
        return error
    return None


def _chat_info(adapter: Any, chat_id: str, loop: Optional[asyncio.AbstractEventLoop]) -> Any:
    """``adapter.get_chat_info`` run on the gateway loop that owns the client; None when it cannot be awaited."""
    if loop is None or not loop.is_running() or asyncio._get_running_loop() is loop:
        return None  # waiting on the loop from its own thread would deadlock
    future = safe_schedule_threadsafe(adapter.get_chat_info(chat_id), loop, logger=logger)
    if future is None:
        return None
    try:
        return future.result(timeout=_PROBE_TIMEOUT_SECS)
    finally:
        future.cancel()


def _unreachable_message(part: str, reason: str) -> str:
    from gateway.channel_directory import load_directory

    platform = part.split(":", 1)[0].strip().lower()
    chats = [c for c in load_directory().get("platforms", {}).get(platform, [])
             if c.get("id") and f"{platform}:{c['id']}" != part.lower()]
    known = ", ".join(f"{platform}:{c['id']} ({c.get('name') or 'unnamed'})" for c in chats[:_MAX_LISTED_CHATS])
    return (
        f"delivery target '{part}' is unreachable: {platform} answered '{reason}', so no run could deliver "
        "there. Use 'origin' for the conversation that creates the job"
        + (f", or a chat this bot knows: {known}." if known else "."))
