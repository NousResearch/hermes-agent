"""``pre_outbound_send_policy``: a plugin decides a message addressed to a chat before it is sent.

Asked where Hermes sends to a named target outside a conversation, before any send lane runs:
``send._handle_send`` (``hermes send``, the dashboard console, a plugin's direct call) and each
platform target of a cron delivery. A reply inside a conversation is not asked here
(``transform_llm_output`` rewrites or withholds those).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Iterable
from typing import Any, Optional

logger = logging.getLogger(__name__)

OUTBOUND_SEND_POLICY_HOOK = "pre_outbound_send_policy"
_DEFAULT_BLOCK_MESSAGE = "Message blocked by policy."


def outbound_send_block(
    source: str, platform: Any, chat_id: Any, thread_id: Any, text: str, media_files: Iterable[Any] = (),
    *, job_id: Any = "",
) -> Optional[str]:
    """The message of the first ``{"action": "block", "message": ...}`` a policy returns for this
    send; None sends it. No registered callback = no work.

    Fails closed: a callback that raises or runs past ``plugins.hook_callback_timeout`` blocks (the
    dispatcher's fail-closed set), and so does a failure to ask at all. Both callers run on a
    worker thread or in a CLI process, so the wait for a callback never sits on an event loop
    (a plugin that calls the synchronous ``send_message_tool`` from a coroutine holds its own loop
    for the whole send, this wait included).
    The payload is plain data (ids, the text, attachment paths): no adapter, config or job object,
    so a policy cannot change what is sent.
    """
    from hermes_cli import lifecycle

    try:
        if not lifecycle.has_hook(OUTBOUND_SEND_POLICY_HOOK):
            return None
        results = lifecycle.invoke_hook(
            OUTBOUND_SEND_POLICY_HOOK, send_id=uuid.uuid4().hex, source=source, platform=str(platform),
            chat_id=str(chat_id), thread_id="" if thread_id is None else str(thread_id), text=text,
            media_paths=[str(item[0] if isinstance(item, (tuple, list)) else item) for item in media_files],
            job_id=str(job_id or ""))
    # CancelledError (an async callback whose await was cancelled) is not an Exception; this caller is a plain
    # thread, never a task being cancelled, so it is one more way a policy failed to answer.
    except (Exception, asyncio.CancelledError) as exc:  # health: allow BLE001 -- an unanswered policy question must block, whatever broke
        logger.warning("%s could not be evaluated; blocking the send", OUTBOUND_SEND_POLICY_HOOK, exc_info=True)
        return f"{OUTBOUND_SEND_POLICY_HOOK} could not be evaluated: {type(exc).__name__}"
    for result in results:
        if isinstance(result, dict) and result.get("action") == "block":
            message = result.get("message")
            return (message.strip()[:500] if isinstance(message, str) else "") or _DEFAULT_BLOCK_MESSAGE
    return None
