"""``pre_gateway_text_send``: outbound counterpart to ``pre_gateway_dispatch`` (#22603).

Async dispatch helper shared by ``BasePlatformAdapter._send_final_text`` (non-streaming) and
``GatewayStreamConsumer._run_loop`` (streaming). Uses ``hermes_cli.lifecycle.ainvoke_hook`` so
``async def`` plugin callbacks are awaited on the gateway event loop instead of stalling it.

Policy contract:
  - First directive wins (``phase="observe"``): the first ``rewrite``, ``block`` or ``allow``
    result decides delivery, matching ``gateway.before_dispatch``.
  - Fail-open on errors, timeouts (``_HOOK_TIMEOUT_BOUNDED_HOOKS``) and ``UninspectableEvent``:
    a misbehaving or hung plugin never blocks all outbound delivery. ``CancelledError`` propagates.
  - Pure JSON-scalar payload (no live runner/session-store handles), so SDK plugins work unchanged
    under both ``plugins.isolation: in_process`` and ``plugins.isolation: host``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

PRE_TEXT_SEND_HOOK = "pre_gateway_text_send"


def _profile_scope(runner: Any, source: Any) -> contextlib.AbstractAsyncContextManager:
    """The runner's secret-hydrating scope for ``source``; a no-op without a real scope manager."""
    resolve = getattr(runner, "_async_profile_scope_for_source", None)
    if not callable(resolve) or source is None:
        return contextlib.nullcontext()
    cm = resolve(source)
    if not hasattr(cm, "__aenter__") or not hasattr(cm, "__aexit__"):
        return contextlib.nullcontext()
    return cm


async def apply_text_send_hooks(
    text: str,
    *,
    platform: str = "",
    session_id: str = "",
    chat_id: str = "",
    mode: str = "non_streaming",
    is_edit: bool = False,
    finalize: bool = True,
    runner: Any = None,
    source: Any = None,
) -> tuple[str, bool]:
    """Apply ``pre_gateway_text_send`` hooks and return ``(text, blocked)``.

    When *blocked* is ``True``, callers must suppress the original message (retracting any
    already-streamed preview) and deliver the returned *text* only when non-empty.
    """
    try:
        async with _profile_scope(runner, source):
            from hermes_cli.lifecycle import ainvoke_hook, has_hook

            if not has_hook(PRE_TEXT_SEND_HOOK):
                return text, False
            results = await ainvoke_hook(
                PRE_TEXT_SEND_HOOK,
                platform=platform,
                session_id=session_id,
                chat_id=chat_id,
                text=text,
                mode=mode,
                is_edit=is_edit,
                finalize=finalize,
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # health: allow BLE001 -- fail-open boundary so a broken plugin cannot halt all outbound delivery
        logger.warning("%s invocation failed (fail-open): %s", PRE_TEXT_SEND_HOOK, exc)
        return text, False

    for result in results:
        if not isinstance(result, dict):
            continue
        action = result.get("action")
        if action == "rewrite":
            new_text = result.get("text")
            if isinstance(new_text, str):
                return new_text, False
        if action == "block":
            fallback = result.get("text")
            return (fallback if isinstance(fallback, str) else ""), True
        if action == "allow":
            break
    return text, False


async def send_final_text_with_hooks(
    adapter: Any, event: Any, session_key: str, text_content: str, metadata: dict[str, Any],
    is_ephemeral_response: bool, ephemeral_ttl: int, record_delivery: Any, reply_to: Any,
) -> None:
    """Apply ``pre_gateway_text_send`` and deliver through ``adapter.send_final_ledgered``."""
    if text_content:
        try:
            text_content, blocked = await apply_text_send_hooks(
                text_content,
                platform=adapter.name,
                session_id=getattr(event, "session_id", "") or "",
                chat_id=event.source.chat_id,
                mode="non_streaming",
                is_edit=False,
                finalize=True,
                runner=adapter.gateway_runner,
                source=event.source,
            )
            if blocked:
                logger.info("[%s] Outbound text blocked by pre_gateway_text_send plugin hook", adapter.name)
                if not text_content:
                    return
        except asyncio.CancelledError:
            raise
        except Exception as err:  # health: allow BLE001 -- fail-open so a hook failure never stops outbound delivery
            logger.warning("[%s] pre_gateway_text_send hook error (fail-open): %s", adapter.name, err)
    if not text_content:
        return
    result, delivery_adapter = await adapter.send_final_ledgered(
        event, session_key, text_content, metadata,
        reply_to=reply_to, is_ephemeral_response=is_ephemeral_response,
    )
    record_delivery(result)
    if ephemeral_ttl and ephemeral_ttl > 0 and result.success and result.message_id:
        delivery_adapter._schedule_ephemeral_delete(event.source.chat_id, result.message_id, ephemeral_ttl)

