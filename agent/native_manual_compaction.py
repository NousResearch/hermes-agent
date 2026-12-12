"""Manual ``/compress`` via OpenAI Responses ``compaction_trigger`` on eligible routes.

Automatic compaction on official Codex OAuth already rides ``context_management`` on normal
turns, but manual ``/compress`` previously fell through to Hermes's local LLM summarizer
(which can take 50–105s on verbose reasoning models). When a route is eligible for native
compaction and no guided ``focus_topic`` was requested, send the active history to the same
``/responses`` endpoint with a terminal ``{"type": "compaction_trigger"}`` input item, capture
the opaque ``compaction`` checkpoint, and hand the compact carrier list back to
``compress_context``'s normal commit/persistence pipeline. Any non-cancel failure falls back
to the local summarizer.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.native_compaction import has_compaction_checkpoint, native_compaction_context_management

logger = logging.getLogger(__name__)

NATIVE_COMPACTION_CHECKPOINT_NOTICE = (
    "[Context compacted natively by the Responses API — encrypted compaction checkpoint attached.]"
)


def _is_cancelled(hard_cancel_event: Any, commit_fence: Any) -> bool:
    if hard_cancel_event is not None and callable(getattr(hard_cancel_event, "is_set", None)):
        if hard_cancel_event.is_set():
            return True
    return bool(commit_fence is not None and getattr(commit_fence, "is_cancelled", False))


def _resolve_native_manual_route(agent: Any, *, force: bool, focus_topic: Optional[str]) -> Optional[tuple[bool, bool, Any, list]]:
    """Return ``(is_codex_backend, is_xai_responses, endpoint, context_management)`` when manual
    ``/compress`` should try native ``compaction_trigger``, else ``None``."""
    if not force or (focus_topic or "").strip():
        return None
    if getattr(agent, "api_mode", None) != "codex_responses":
        return None
    from agent.context_compressor import ContextCompressor

    if not isinstance(getattr(agent, "context_compressor", None), ContextCompressor):
        return None
    client = getattr(agent, "client", None)
    responses_api = getattr(client, "responses", None)
    if not callable(getattr(responses_api, "create", None)):
        return None
    from agent.codex_responses_adapter import classify_responses_route

    is_codex_backend, is_xai_responses, endpoint = classify_responses_route(agent)
    context_management = native_compaction_context_management(
        agent, is_codex_backend=is_codex_backend, is_xai_responses=is_xai_responses, endpoint=endpoint,
    )
    if not context_management:
        return None
    return is_codex_backend, is_xai_responses, endpoint, context_management


def _extract_compaction_items(
    final_response: Any, *, issuer_kind: str, issuer_model: Optional[str],
) -> list[dict[str, Any]]:
    """Extract and provenance-stamp ``type == "compaction"`` items from a completed Responses object."""
    output = getattr(final_response, "output", None)
    if not isinstance(output, list) or not output:
        return []
    from agent.codex_responses_adapter import _normalize_codex_response

    normalized_msg, _ = _normalize_codex_response(
        final_response, issuer_kind=issuer_kind, issuer_model=issuer_model, recover_leaked_tool_call=False,
    )
    raw_items = getattr(normalized_msg, "codex_reasoning_items", None)
    if not isinstance(raw_items, list):
        return []
    return [
        item for item in raw_items
        if isinstance(item, dict)
        and item.get("type") == "compaction"
        and isinstance(item.get("encrypted_content"), str)
        and bool(item["encrypted_content"].strip())
    ]


def _build_compacted_messages(
    messages: list[dict[str, Any]], compaction_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the compact active transcript carrying the server-issued checkpoint."""
    from agent.context_compressor import _fresh_compaction_message_copy

    compacted: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            compacted.append(_fresh_compaction_message_copy(msg))
            break
    compacted.append({
        "role": "assistant",
        "content": NATIVE_COMPACTION_CHECKPOINT_NOTICE,
        "codex_reasoning_items": compaction_items,
    })
    return compacted


def try_native_manual_compaction(
    agent: Any,
    messages: list[dict[str, Any]],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    hard_cancel_event: Any = None,
    commit_fence: Any = None,
) -> Optional[list[dict[str, Any]]]:
    """Attempt manual compaction via Responses ``compaction_trigger``; return compacted messages or ``None``
    to fall back to the local summarizer. Explicit cancellation raises ``AuxiliaryExplicitCancellation``."""
    route = _resolve_native_manual_route(agent, force=force, focus_topic=focus_topic)
    if route is None or not messages:
        return None
    if _is_cancelled(hard_cancel_event, commit_fence):
        raise AuxiliaryExplicitCancellation()

    is_codex_backend, is_xai_responses, endpoint, context_management = route
    from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity
    from agent.codex_runtime import _consume_codex_event_stream
    from agent.sdk_transform_bypass import bypass_sdk_request_transform
    from agent.transports.codex import ResponsesApiTransport

    sys_prompt = system_message or getattr(agent, "_cached_system_prompt", "") or ""
    api_messages = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + list(messages)
    prepare_fn = getattr(agent, "_prepare_messages_for_non_vision_model", None)
    if callable(prepare_fn):
        api_messages = prepare_fn(api_messages)
    transport = agent._get_transport() if callable(getattr(agent, "_get_transport", None)) else ResponsesApiTransport()
    timeout_fn = getattr(agent, "_resolved_api_call_timeout", None)
    timeout = timeout_fn() if callable(timeout_fn) else None
    cache_scope_id = getattr(agent, "_prompt_cache_scope", None) or getattr(agent, "session_id", None)

    resp_kwargs = transport.build_kwargs(
        model=agent.model,
        messages=api_messages,
        tools=getattr(agent, "tools", None),
        reasoning_config={"enabled": True, "effort": "low"},
        session_id=getattr(agent, "session_id", None),
        cache_scope_id=cache_scope_id,
        base_url=getattr(agent, "base_url", None),
        timeout=timeout,
        provider=getattr(agent, "provider", None),
        is_codex_backend=is_codex_backend,
        is_xai_responses=is_xai_responses,
        replay_encrypted_reasoning=bool(getattr(agent, "_codex_reasoning_replay_enabled", True)),
        context_management=context_management,
    )
    # Threshold compaction is replaced by the explicit terminal trigger on this request.
    resp_kwargs.pop("context_management", None)
    input_items = list(resp_kwargs.get("input") or [])
    input_items.append({"type": "compaction_trigger"})
    resp_kwargs["input"] = input_items

    issuer_kind = _classify_responses_issuer(
        is_xai_responses=is_xai_responses,
        is_codex_backend=is_codex_backend,
        base_url=getattr(agent, "base_url", None),
        endpoint=endpoint,
    )
    issuer_model = _wire_model_identity(resp_kwargs.get("model") or agent.model)

    def _on_event(_event: Any) -> None:
        if _is_cancelled(hard_cancel_event, commit_fence):
            raise AuxiliaryExplicitCancellation()

    try:
        stream_kwargs = bypass_sdk_request_transform({**resp_kwargs, "stream": True})
        event_stream = agent.client.responses.create(**stream_kwargs)
        if hasattr(event_stream, "output"):
            final_response = event_stream
        else:
            final_response = _consume_codex_event_stream(
                event_stream, model=str(issuer_model or agent.model), on_event=_on_event,
            )
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:
        logger.warning(
            "Native manual compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None

    if _is_cancelled(hard_cancel_event, commit_fence):
        raise AuxiliaryExplicitCancellation()

    compaction_items = _extract_compaction_items(
        final_response, issuer_kind=issuer_kind, issuer_model=issuer_model,
    )
    if not has_compaction_checkpoint(compaction_items):
        logger.warning(
            "Native manual compaction via compaction_trigger returned no checkpoint item; falling back to local summarizer",
        )
        return None

    compacted = _build_compacted_messages(messages, compaction_items)
    compressor = agent.context_compressor
    compressor._last_compression_made_progress = True
    compressor._last_compress_aborted = False
    compressor._last_compress_refused_would_grow = False
    compressor._last_summary_fallback_used = False
    compressor._last_feasibility_skip = False
    compressor._last_summary_error = None
    compressor.note_native_compaction_checkpoint()
    logger.info(
        "Native manual compaction succeeded via compaction_trigger: %d -> %d messages (%d checkpoint item(s))",
        len(messages), len(compacted), len(compaction_items),
    )
    return compacted


def dispatch_native_or_local_summary(
    agent: Any, messages: list[dict[str, Any]], local_dispatch: Any, *local_args: Any,
    system_message: Optional[str], force: bool, focus_topic: Optional[str], **local_kwargs: Any,
) -> Any:
    """Try native manual compaction first, falling back to ``local_dispatch`` when ineligible or unavailable."""
    compacted = try_native_manual_compaction(
        agent, messages, system_message=system_message, force=force, focus_topic=focus_topic,
        hard_cancel_event=local_kwargs.get("hard_cancel_event"), commit_fence=local_kwargs.get("commit_fence"),
    )
    if compacted is not None:
        return compacted
    return local_dispatch(agent, messages, *local_args, **local_kwargs)

