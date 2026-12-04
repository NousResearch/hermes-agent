"""Slack-only validation for the optional native thread wake proof."""
import logging
import re

from gateway.platforms.thread_wake import request_thread_wake


logger = logging.getLogger(__name__)


def _stamp(value):
    return tuple(int(part) for part in value.split('.'))


async def plugin_thread_wake(adapter, *, channel_id: str, thread_ts: str, message_ts: str,
                             user_id: str, team_id: str, is_dm: bool, sender_is_bot: bool) -> bool:
    if (is_dm or sender_is_bot or not team_id or not user_id
            or not re.fullmatch(r'\d+\.\d{6}', thread_ts or '')
            or not re.fullmatch(r'\d+\.\d{6}', message_ts or '')
            or _stamp(message_ts) <= _stamp(thread_ts)):
        return False
    bot_user_id = adapter._team_bot_user_ids.get(team_id, adapter._bot_user_id) or ''
    if not bot_user_id:
        return False
    return await request_thread_wake(adapter, chat_id=channel_id, thread_id=thread_ts,
                                     message_id=message_ts, user_id=user_id, scope_id=team_id,
                                     transport_user_id=bot_user_id)


async def channel_gate_allows(
    adapter, *, channel_id: str, routing_text: str, bot_uid: str, is_mentioned: bool,
    is_thread_reply: bool, event_thread_ts, user_id: str, team_id: str, is_dm: bool,
    force_process: bool, message_ts: str = "", sender_is_bot: bool = True) -> bool:
    """Channel/MPIM gate: respond in a free-response channel (still gated by
    ``thread_require_mention``), when @mentioned, or when a wake check passes. Always silent
    outside ``allowed_channels`` or when addressed to another user; ``force_process`` skips only
    the mention rule."""
    allowed_channels = adapter._slack_allowed_channels()
    if allowed_channels and channel_id not in allowed_channels:
        logger.debug("[Slack] Ignoring message in non-allowed channel: %s", channel_id)
        return False
    self_uids = {u for u in (bot_uid, adapter._bot_user_id) if u}
    if (
        adapter._slack_ignore_other_user_mentions() and not is_mentioned
        and not adapter._slack_message_mentions_self(routing_text, self_uids)
        and adapter._slack_message_addressed_to_other_user(routing_text, self_uids)):
        logger.debug(
            "[Slack] Ignoring message addressed to another user in channel %s", channel_id)
        return False
    thread_gated = adapter._slack_thread_require_mention() and is_thread_reply and not is_mentioned
    if force_process:
        return True
    free_channel = adapter._slack_is_free_channel(channel_id)
    if not free_channel and adapter._slack_strict_mention() and not is_mentioned:
        return False  # Strict mode: ignore until @-mentioned again
    if thread_gated:
        logger.debug(
            "[Slack] Ignoring thread reply without mention "
            "(thread_require_mention=true): channel=%s thread_ts=%s", channel_id,
            event_thread_ts)
        return False
    if free_channel:
        return True
    if not is_mentioned:
        if await adapter._should_wake_on_unmentioned_message(
            event_thread_ts=event_thread_ts, channel_id=channel_id, user_id=user_id,
            team_id=team_id, is_thread_reply=is_thread_reply,
            chat_type="dm" if is_dm else "group"):
            return True
        return is_thread_reply and await plugin_thread_wake(
            adapter, channel_id=channel_id, thread_ts=event_thread_ts, message_ts=message_ts,
            user_id=user_id, team_id=team_id, is_dm=is_dm, sender_is_bot=sender_is_bot)
    return True
