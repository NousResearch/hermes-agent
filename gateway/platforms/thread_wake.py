"""Profile-bound optional thread wake proofs. No session, authorization or delivery writes."""
import asyncio
import logging

from gateway.session import SessionSource
from hermes_cli.lifecycle import ainvoke_hook

logger = logging.getLogger(__name__)


async def request_thread_wake(adapter, *, chat_id: str, thread_id: str, message_id: str,
                              user_id: str, scope_id: str, transport_user_id: str) -> bool:
    """Ask the canonically routed profile's Slack proof hook to permit normal intake.

    Only an explicit wake directive counts. Normal sender/channel/mention gates run
    before this optional path; runner authorization and dispatch hooks still run after it.
    A raw source intentionally avoids build_source's legacy active-profile fallback.
    """
    runner = getattr(adapter, 'gateway_runner', None)
    if runner is None or getattr(adapter.platform, 'value', adapter.platform) != 'slack':
        return False
    try:
        source = SessionSource(platform=adapter.platform, chat_id=chat_id, chat_type='group',
                               thread_id=thread_id, user_id=user_id, scope_id=scope_id,
                               message_id=message_id, is_bot=False)
        if adapter._canonicalize(source) is None or getattr(source, 'profile_route_rejected', False):
            return False
        async with runner._async_profile_scope_for_source(source):
            results = await asyncio.wait_for(ainvoke_hook(
                'slack_thread_wake', source=source, message_id=message_id,
                bot_user_id=transport_user_id), timeout=30)
        return any(isinstance(result, dict) and result.get('action') == 'wake' for result in results)
    except Exception:
        # Missing/failed proof never broadens admission or changes the mention path.
        logger.debug('Optional thread wake proof unavailable', exc_info=True)
        return False
