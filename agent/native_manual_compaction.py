"""Manual ``/compress`` via OpenAI Responses ``compaction_trigger`` on eligible routes.

Automatic compaction on official Codex OAuth already rides ``context_management`` on normal
turns, keeping the full plaintext transcript locally and rebuilding the wire around the
newest ``type == "compaction"`` checkpoint. Manual ``/compress`` preserves that invariant:
send the active history with a terminal ``{"type": "compaction_trigger"}`` item, attach the
stamped opaque checkpoint to the newest assistant row (preserving every plaintext message so
model switches, fallbacks, or disabled replay never lose history), and run inside
``_run_summary_dispatch``'s attempt lifecycle. Any non-cancel failure falls back to the local
summarizer.
"""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Any, Callable, Optional

from agent.native_compaction import _is_compaction_item, native_compaction_context_management

logger = logging.getLogger(__name__)

NATIVE_COMPACTION_CHECKPOINT_NOTICE = (
    "[Context compacted natively by the Responses API — encrypted compaction checkpoint attached.]"
)


def _checkpoint_payloads(messages: list[dict[str, Any]]) -> set[str]:
    payloads: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        items = msg.get("codex_reasoning_items")
        if not isinstance(items, list):
            continue
        for item in items:
            if _is_compaction_item(item):
                enc = item.get("encrypted_content")
                if isinstance(enc, str) and enc.strip():
                    payloads.add(enc)
    return payloads


def has_new_native_compaction_checkpoint(
    original_messages: list[dict[str, Any]], compressed: list[dict[str, Any]],
) -> bool:
    """True when ``compressed`` carries a newly attached ``compaction`` checkpoint not already in
    ``original_messages``. Stateless so no side-channel flag on the compressor can leak across
    cancelled, superseded, or store-less attempts."""
    new_payloads = _checkpoint_payloads(compressed)
    return bool(new_payloads) and bool(new_payloads - _checkpoint_payloads(original_messages))


def _resolve_native_manual_route(
    agent: Any, *, force: bool, focus_topic: Optional[str],
) -> Optional[tuple[bool, bool, Any, list]]:
    """Return ``(is_codex_backend, is_xai_responses, endpoint, context_management)`` when manual
    ``/compress`` should try native ``compaction_trigger``, else ``None``."""
    if not force or (focus_topic or "").strip():
        return None
    if getattr(agent, "api_mode", None) != "codex_responses":
        return None
    if not bool(getattr(agent, "_codex_reasoning_replay_enabled", True)):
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
    if _response_status(final_response) != "completed":
        return []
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
        if _is_compaction_item(item)
        and isinstance(item.get("encrypted_content"), str)
        and bool(item["encrypted_content"].strip())
    ]


def _build_compacted_messages(
    messages: list[dict[str, Any]], compaction_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve plaintext history and attach the new checkpoint to the newest assistant row."""
    from agent.context_compressor import (
        _fresh_compaction_message_copy,
        _last_assistant_index,
        drop_shadowed_checkpoints,
    )

    compacted = [_fresh_compaction_message_copy(m) if isinstance(m, dict) else m for m in messages]
    carrier_idx = _last_assistant_index(compacted)
    if carrier_idx >= 0:
        existing = compacted[carrier_idx].get("codex_reasoning_items")
        kept_non_cp = [
            item for item in (existing if isinstance(existing, list) else [])
            if not _is_compaction_item(item)
        ]
        compacted[carrier_idx]["codex_reasoning_items"] = list(compaction_items) + kept_non_cp
    else:
        compacted.append({
            "role": "assistant",
            "content": NATIVE_COMPACTION_CHECKPOINT_NOTICE,
            "codex_reasoning_items": list(compaction_items),
        })
    drop_shadowed_checkpoints(compacted)
    return compacted


#: Responses stream events that end a response, and the status each one reports.
_TERMINAL_EVENTS = {"response.completed": "completed", "response.incomplete": "incomplete", "response.failed": "failed"}


def _response_status(response: Any) -> Optional[str]:
    """A materialized Responses object's lowercased ``status``; None when it reports none."""
    return str(getattr(response, "status", "") or "").strip().lower() or None


def _stream_compaction_response(
    agent: Any, guard: Any, request: dict[str, Any], model: str,
) -> tuple[Any, Optional[str]]:
    """Send the compaction request and consume it to its terminal event: ``(final_response, status)``.

    ``status`` is the terminal status the provider reported (``completed``, ``incomplete``, ``failed``,
    ...), or None when the stream ended without a terminal event (truncated) or the object has no status."""
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, _close_quietly
    from agent.codex_runtime import _consume_codex_event_stream
    from agent.sdk_transform_bypass import bypass_sdk_request_transform

    event_stream = agent.client.responses.create(**bypass_sdk_request_transform(request))
    guard.adopt_stream(event_stream)
    if guard.cancel_requested():
        guard.close_attempt_stream("late cancelled native manual compaction stream close failed")
        raise AuxiliaryExplicitCancellation()
    terminal: Optional[str] = None

    def _on_event(ev: Any) -> None:
        nonlocal terminal
        ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else None)
        terminal = _TERMINAL_EVENTS.get(ev_type, terminal)
        guard.on_event(ev)

    try:
        if hasattr(event_stream, "output"):
            final_response = event_stream
            terminal = _response_status(event_stream)
        else:
            final_response = _consume_codex_event_stream(event_stream, model=model, on_event=_on_event)
    finally:
        guard.release_stream(event_stream)
        _close_quietly(event_stream, "native manual compaction stream close failed")
    if guard.cancel_requested():
        raise AuxiliaryExplicitCancellation()
    return final_response, terminal


def _observed_compaction_attempt(agent: Any, guard: Any, request: dict[str, Any], model: str) -> Any:
    """Run the compaction request as the ``compression`` auxiliary call it replaces; the completed response,
    or None when the provider did not complete it.

    The request carries the whole transcript and is billed whether or not a checkpoint comes back, so
    observers get the same ``pre/post_auxiliary_call`` pair as the local summarizer and the reported
    usage is recorded. Any terminal response (``completed``, ``incomplete``, ``failed``) carries the
    provider's usage, so it is recorded for each; only ``completed`` may yield a checkpoint. A stream with
    no terminal event reports usage unknown."""
    from agent.aux_accounting import ServingCredential, record_aux_usage
    from agent.auxiliary_hooks import finish_aux_call_hooks, start_aux_call_hooks

    hooks = start_aux_call_hooks(
        aux_task="compression", metadata={"api_request_id": f"aux-{uuid.uuid4().hex}"}, client=agent.client,
        kwargs=request, provider=str(agent.provider or ""), model=str(agent.model or ""),
        api_mode="codex_responses", streaming=False,  # consumed here, not handed back unread
    )
    try:
        final_response, status = _stream_compaction_response(agent, guard, request, model)
    except BaseException as exc:
        finish_aux_call_hooks(hooks, error=exc)
        raise
    if status is None:
        finish_aux_call_hooks(hooks, error=ConnectionError("compaction response ended without a terminal status"))
        return None
    record_aux_usage(final_response, "compression", provider=agent.provider, base_url=agent.base_url,
                     serving=ServingCredential.of(agent.client), api_mode="codex_responses")
    # The reply is a Responses object: observers get its normalized usage, never its content.
    normalized = None if hooks is None else (None, None, agent._usage_summary_for_api_request_hook(final_response))
    if status != "completed":
        # ``status`` of a materialized reply is provider text: only the known terminal names reach the error.
        shown = status if status in _TERMINAL_EVENTS.values() else "not completed"
        finish_aux_call_hooks(hooks, error=RuntimeError(f"compaction response {shown}"), normalized=normalized)
        return None
    finish_aux_call_hooks(hooks, final_response, normalized=normalized)
    return final_response


def try_native_manual_compaction(
    agent: Any,
    messages: list[dict[str, Any]],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    check_stale: Optional[Callable[[Any], None]] = None,
) -> Optional[list[dict[str, Any]]]:
    """Attempt manual compaction via Responses ``compaction_trigger``; returns checkpointed
    messages or ``None`` to fall back to the local summarizer."""
    if not messages:
        return None

    # Keep heavy runtime imports lazy so importing conversation_compression never pulls
    # Codex/memory/transport modules into minimal bootstrap/updater environments.
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, _CodexStreamGuard

    guard: Optional[_CodexStreamGuard] = None
    done = threading.Event()
    watcher: Optional[threading.Thread] = None
    try:
        route = _resolve_native_manual_route(agent, force=force, focus_topic=focus_topic)
        if route is None:
            return None

        is_codex_backend, is_xai_responses, endpoint, context_management = route
        from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity
        from agent.memory_provider import spawn_context_thread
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
            replay_encrypted_reasoning=True,
            context_management=context_management,
        )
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
        total_timeout = float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None
        # Pass client=None so a timeout closes only this attempt's stream, never agent.client.
        guard = _CodexStreamGuard(None, total_timeout)
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()

        def _watch_cancel() -> None:
            while not done.wait(0.05):
                if guard is not None and guard.cancel_requested():
                    guard.close_attempt_stream("cancelled native manual compaction stream close failed")
                    return

        watcher = spawn_context_thread(_watch_cancel, name="native-manual-compaction-cancel", daemon=True)
        watcher.start()
        guard.start()
        final_response = _observed_compaction_attempt(
            agent, guard, {**resp_kwargs, "stream": True}, str(issuer_model or agent.model))
        if final_response is None:
            logger.warning(
                "Native manual compaction did not complete; falling back to local summarizer",
            )
            return None
        compaction_items = _extract_compaction_items(
            final_response, issuer_kind=issuer_kind, issuer_model=issuer_model,
        )
        if not compaction_items:
            logger.warning(
                "Native manual compaction via compaction_trigger returned no checkpoint item; falling back to local summarizer",
            )
            return None

        compacted = _build_compacted_messages(messages, compaction_items)
        compressor = agent.context_compressor
        if callable(check_stale):
            check_stale(compressor)
        compressor._last_compression_made_progress = True
        compressor._last_compress_aborted = False
        compressor._last_compress_refused_would_grow = False
        compressor._last_summary_fallback_used = False
        compressor._last_feasibility_skip = False
        compressor._last_summary_error = None
        compressor.note_native_compaction_checkpoint()
        logger.info(
            "Native manual compaction succeeded via compaction_trigger: %d messages with %d checkpoint item(s)",
            len(compacted), len(compaction_items),
        )
        return compacted
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:
        if guard is not None and guard.cancel_requested():
            raise AuxiliaryExplicitCancellation() from exc
        logger.warning(
            "Native manual compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None
    finally:
        done.set()
        if guard is not None:
            guard.finish()
        if watcher is not None:
            watcher.join(timeout=0.5)


def wrap_compress_with_native_manual(
    agent: Any,
    compress_fn: Callable[..., Any],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    check_stale: Optional[Callable[[Any], None]] = None,
) -> Callable[..., Any]:
    """Wrap ``compress_fn`` so native ``compaction_trigger`` runs first inside ``_run_summary_dispatch``."""
    if not force or (focus_topic or "").strip():
        return compress_fn

    def _dispatch(msgs: list[dict[str, Any]], **kw: Any) -> Any:
        compacted = try_native_manual_compaction(
            agent, msgs, system_message=system_message, force=force, focus_topic=focus_topic,
            check_stale=check_stale,
        )
        if compacted is not None:
            return compacted
        return compress_fn(msgs, **kw)

    return _dispatch
