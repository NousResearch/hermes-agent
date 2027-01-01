"""Response intake for the conversation turn loop: normalize the raw provider response into
the assistant message, splice agent-as-provider projections, fire ``post_api_request``, relay
reasoning to the progress callback, and apply the incomplete-scratchpad / Codex-incomplete
continuation guards. Nothing here imports ``agent.conversation_loop`` at module level (cycle).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Dict, Optional

from agent.dsml_markup import strip_dsml_markup
from agent.interrupt_control import note_model_response
from agent.provider_projection import splice_provider_projection
from agent.reasoning_carriers import typed_block_reasoning
from agent.reasoning_promotion import is_signed_thinking_block
from agent.stream_ending import REASONING_DEADLINE_EXCEEDED
from agent.think_scrubber import THINK_TAG_NAMES
from agent.tool_guardrails import _reset_read_dedup_caches
from agent.trajectory import has_incomplete_scratchpad
from agent.turn_truncation import (
    CODEX_FALLBACK_ACTIVATED, continue_codex_incomplete, normalize_response_for_agent, partial_result,
    transform_held_text,
)

logger = logging.getLogger("agent.conversation_loop")

PERSISTENT_DEADLINE_EXPIRED_NOTICE = (
    "⏱️ GPT-6.3 Astra's Persistent reasoning deadline (24h) expired before the model finished this turn. "
    "Partial work above was kept; send a new message to start a fresh 24-hour window."
)


def end_turn_on_expired_deadline(
    agent: Any, assistant_message: Any, finish_reason: str, *, messages: list, conversation_history: Any,
    api_call_count: int, effective_task_id: Any,
) -> dict[str, Any]:
    """``incomplete`` + ``reasoning_deadline_exceeded``: end the turn with ONE request. Repeating ``"24h"`` does
    not renew the cutoff, so the generic incomplete-continuation path would only burn identical requests.
    Keeps any partial text/reasoning/timing items in history and reports the deadline to the user."""
    from agent.message_metadata import append_message

    agent._codex_incomplete_retries = 0
    agent._codex_reasoning_only_streak = 0
    interim_msg = agent._build_assistant_message(assistant_message, finish_reason)
    partial_text = (interim_msg.get("content") or "").strip() if isinstance(interim_msg.get("content"), str) else ""
    if (sent := transform_held_text(agent, partial_text)) != partial_text:
        partial_text = interim_msg["content"] = sent
    if partial_text or interim_msg.get("reasoning") or interim_msg.get("codex_reasoning_items"):
        append_message(messages, interim_msg)
    logger.warning("%sPersistent reasoning deadline exceeded; ending turn without continuation.", agent.log_prefix)
    if not agent.quiet_mode:
        agent._vprint(f"{agent.log_prefix}{PERSISTENT_DEADLINE_EXPIRED_NOTICE}", force=True)
    agent._cleanup_task_resources(effective_task_id)
    agent._persist_session(messages, conversation_history)
    final = f"{partial_text}\n\n{PERSISTENT_DEADLINE_EXPIRED_NOTICE}" if partial_text else PERSISTENT_DEADLINE_EXPIRED_NOTICE
    result = partial_result(messages, api_call_count, final, error=REASONING_DEADLINE_EXCEEDED,
                            answer_kept=bool(partial_text))
    return {**result, "answer_text": partial_text} if partial_text else result

# One alternation over the shared tag list so this path tracks every tag the scrubber hides
# (the old 3-of-9 list leaked <thinking>/<思考>/... previews), case-insensitive like the scrubber.
_THINK_TAG_ALT = "|".join(re.escape(name) for name in THINK_TAG_NAMES)
_REASONING_TAG_RE = re.compile(rf'</?(?:{_THINK_TAG_ALT})>', re.IGNORECASE)
_INLINE_REASONING_RE = re.compile(
    rf'<(?:{_THINK_TAG_ALT})>(.*?)</(?:{_THINK_TAG_ALT})>',
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class ResponseIntakeVerdict:
    """``action``: ``"fallthrough"`` (process ``assistant_message``), ``"continue"`` (retry the
    iteration: incomplete scratchpad / Codex continuation) or ``"return"`` (``result`` is the
    turn's result dict). ``assistant_message``/``finish_reason`` are the normalized outputs;
    ``active_system_prompt`` is rebound after a Codex reasoning-only fallover (#67321)."""

    action: str
    assistant_message: Any
    finish_reason: Any
    result: Optional[dict[str, Any]] = None
    active_system_prompt: Any = None


# Typed content blocks that are never the visible answer, whatever text key they carry.
_NON_VISIBLE_PART_TYPES = frozenset({"thinking", "reasoning", "redacted_thinking", "summary_text", "reasoning_summary"})


def is_non_visible_part(part: Any) -> bool:
    """True for a typed thinking/reasoning/summary/redacted block (incl. OpenRouter ``reasoning.*``)."""
    kind = str(part.get("type") or "").strip().lower() if isinstance(part, dict) else ""
    return kind in _NON_VISIBLE_PART_TYPES or kind.startswith("reasoning.")


def coerce_content_text(raw: Any) -> str:
    """Some OpenAI-compatible servers (llama-server) return content as dict/list, which
    crashes downstream ``.strip()``; normalize to str (multimodal lists → text parts; typed
    thinking/reasoning blocks are never text). The stored answer's decoder: a 5xx probe replay
    shows exactly this text (``replay_message_parts``)."""
    if isinstance(raw, dict):
        return raw.get("text", "") or raw.get("content", "") or json.dumps(raw)
    if isinstance(raw, list):
        parts = []
        for part in raw:
            if isinstance(part, str):
                parts.append(part)
            elif is_non_visible_part(part):
                continue
            elif isinstance(part, dict) and part.get("type") == "text":
                # A null text block must not discard a valid structured refusal during replay.
                if isinstance(text := part.get("text", ""), str):
                    parts.append(text)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return "\n".join(parts)
    return str(raw)


def _moa_aggregator_for_hook(agent: Any) -> dict[str, str] | None:
    """Provider and model that wrote a MoA turn's response, or None off the MoA path: the payload's own
    ``provider``/``model`` name the virtual preset, which has no price."""
    from agent.moa_loop import MoAClient

    client = agent.client
    slot = client.last_aggregator_slot if isinstance(client, MoAClient) else None
    if not isinstance(slot, dict) or not slot.get("model"):
        return None
    return {"provider": slot.get("provider") or "", "model": slot["model"]}


def _fire_post_api_request_hook(
    agent: Any, response: Any, assistant_message: Any, finish_reason: Any, *, api_messages: Any,
    api_call_count: Any, api_duration: Any, api_start_time: Any, api_request_id: Any,
    effective_task_id: Any, turn_id: Any,
) -> None:
    from agent.conversation_loop import _moa_reference_metrics_for_hook
    from agent.prompt_cache_clock import sent_write_tier

    if getattr(agent, "_loop_aux_task", None):  # a plugin session fork (begin_loop_aux_attempt)
        from agent.auxiliary_hooks import end_loop_aux_attempt
        end_loop_aux_attempt(agent, response, normalized=(
            assistant_message, finish_reason,
            agent._usage_summary_for_api_request_hook(response, write_tier=sent_write_tier(agent))))
        return
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook as _invoke_hook
        if has_hook("post_api_request"):
            write_tier = sent_write_tier(agent)
            _invoke_hook(
                "post_api_request",
                task_id=effective_task_id,
                turn_id=turn_id,
                api_request_id=api_request_id,
                session_id=agent.session_id or "",
                platform=agent.platform or "",
                model=agent.model,
                provider=agent.provider,
                base_url=agent.base_url,
                api_mode=agent.api_mode,
                api_call_count=api_call_count,
                api_duration=api_duration,
                started_at=api_start_time,
                ended_at=api_start_time + api_duration,
                # First stream chunk time (epoch s); None if not streamed / no chunk.
                # TTFB = first_chunk_at - started_at.
                first_chunk_at=getattr(agent, "_last_api_first_chunk_at", None),
                finish_reason=finish_reason,
                message_count=len(api_messages),
                response_model=getattr(response, "model", None),
                response=agent._api_response_payload_for_hook(
                    response, assistant_message, finish_reason=finish_reason, write_tier=write_tier
                ),
                usage=agent._usage_summary_for_api_request_hook(response, write_tier=write_tier),
                context_length=getattr(getattr(agent, "context_compressor", None), "context_length", None),
                assistant_message=assistant_message,
                assistant_content_chars=len(assistant_message.content or ""),
                assistant_tool_call_count=len(getattr(assistant_message, "tool_calls", None) or []),
                moa_references=_moa_reference_metrics_for_hook(agent),
                moa_aggregator=_moa_aggregator_for_hook(agent),
            )
    except Exception:
        pass


def _reasoning_preview(agent: Any, content: str, assistant_message: Any = None) -> str:
    """Reasoning text for the ``reasoning.available`` progress event, or ``""`` when the turn
    carries no reasoning at all.

    The structured extractor (``agent._extract_reasoning``) is authoritative: native
    ``reasoning`` / ``reasoning_content`` / ``reasoning_details`` first, else inline think blocks
    over the shared ``THINK_TAG_NAMES`` set. Only when no extractor is available do we match the
    inline blocks ourselves. Plain reply text is never reasoning — clients render this event as
    the turn's thinking block (Desktop ``message-stream.ts`` → ``appendReasoningDelta``), so
    forwarding the answer here prints it twice and dresses visible output up as internal
    reasoning (#132477, #118934, #13007)."""
    extractor = getattr(agent, "_extract_reasoning", None)
    if callable(extractor) and assistant_message is not None:
        extracted = extractor(assistant_message)
        if isinstance(extracted, str) and extracted.strip():
            return extracted.strip()
    if not content:
        return ""
    return "\n\n".join(
        block.strip() for block in _INLINE_REASONING_RE.findall(content) if block and block.strip()
    )


def _relay_thinking(agent: Any, content: str, assistant_message: Any = None) -> None:
    """Relay the model's output to the progress callback: a subagent sends its first line to the
    parent display; a top-level agent with a structured callback gets ``reasoning.available``
    carrying extracted reasoning only — never the visible reply (#132477)."""
    _think_text = _REASONING_TAG_RE.sub('', strip_dsml_markup(content or "").strip()).strip()
    first_line = _think_text.split('\n')[0][:80] if _think_text else ""

    if getattr(agent, '_delegate_depth', 0) > 0:
        # Subagent lane: an activity preview for the parent, never a reasoning block.
        if first_line:
            try:
                agent.tool_progress_callback("_thinking", first_line)
            except Exception:
                pass
        return

    # Native reasoning already went out as ``reasoning.delta`` for this model response (the flag
    # resets per response in _reset_stream_delivery_tracking); re-emitting it as
    # ``reasoning.available`` renders the same thinking twice (#132477).
    if getattr(agent, "_native_reasoning_streamed", False):
        return

    reasoning_text = _reasoning_preview(agent, content, assistant_message)
    if not reasoning_text:
        return
    try:
        agent.tool_progress_callback("reasoning.available", "_thinking", reasoning_text[:500], None)
    except Exception:
        pass


def _is_finished_empty_machinery_reply(agent: Any, assistant_message: Any, response: Any, messages: Any) -> bool:
    """True for a Codex reply that finished with nothing visible and no tool call, to a machinery
    turn no tool has followed. A reply cut off by output budget (or any status other than
    ``completed``) is not finished and keeps the continuation."""
    from agent.turn_empty_response import _notification_turn_without_tool_round
    from agent.turn_response_check import _codex_finish_reason

    status = getattr(response, "status", None)
    if not (isinstance(status, str) and status.strip().lower() == "completed"):
        return False
    return (
        _codex_finish_reason(response) == "stop"
        and not getattr(assistant_message, "tool_calls", None)
        and not agent._has_content_after_think_block(assistant_message.content or "")
        and _notification_turn_without_tool_round(messages)
    )


def normalize_model_response(
    agent: Any, *, response: Any, messages: Any, api_messages: Any, conversation_history: Any,
    api_call_count: Any, api_duration: Any, api_start_time: Any, api_request_id: Any,
    effective_task_id: Any, turn_id: Any, active_system_prompt: Any = None,
) -> ResponseIntakeVerdict:
    """Normalize ``response`` into ``assistant_message`` (str content, never dict/list) and run
    the post-response hooks and continuation guards, in the original order."""
    assistant_message = normalize_response_for_agent(agent, response)
    # The response boundary: every queued correction sent before this request was read (EDGE-031).
    note_model_response(agent)
    # A request-local recovery hint has now been consumed. Clear it before any
    # response guard can continue; another empty response may queue a fresh hint.
    agent._empty_response_retry_hint = None
    finish_reason = assistant_message.finish_reason

    def _verdict(action: str, result: Optional[dict[str, Any]] = None) -> ResponseIntakeVerdict:
        return ResponseIntakeVerdict(
            action=action, assistant_message=assistant_message, finish_reason=finish_reason,
            result=result, active_system_prompt=active_system_prompt,
        )

    if assistant_message.content is not None and not isinstance(assistant_message.content, str):
        # Coercion drops signed thinking blocks: their veto on reasoning promotion survives it.
        if isinstance(assistant_message.content, list) and any(map(is_signed_thinking_block, assistant_message.content)):
            assistant_message.reasoning_promotion_veto = True
        # Coercion drops typed thinking blocks: keep their readable text as the reasoning first, so
        # history (and the thinking-mode ``reasoning_content`` echo) still carries it.
        if not assistant_message.reasoning and not assistant_message.reasoning_content:
            if typed := typed_block_reasoning(assistant_message.content):
                assistant_message.reasoning = typed
        assistant_message.content = coerce_content_text(assistant_message.content)

    # Agent-as-provider projection: splice the provider-agent's own tool work in as
    # call/result rows before this turn's assistant message; no-op for ordinary providers.
    splice_provider_projection(agent, response, messages)

    _fire_post_api_request_hook(
        agent, response, assistant_message, finish_reason, api_messages=api_messages,
        api_call_count=api_call_count, api_duration=api_duration, api_start_time=api_start_time,
        api_request_id=api_request_id, effective_task_id=effective_task_id, turn_id=turn_id,
    )
    from hermes_cli.observability.shared_metrics_harness import record_reply_content
    record_reply_content(agent, response, assistant_message)

    content = assistant_message.content
    if content and not agent.quiet_mode:
        if agent.verbose_logging:
            agent._vprint(f"{agent.log_prefix}🤖 Assistant: {content}")
        else:
            agent._vprint(f"{agent.log_prefix}🤖 Assistant: {content[:100]}{'...' if len(content) > 100 else ''}")
    # Gate on the callback alone, not on non-empty content: a tool-call-only turn (empty content)
    # still carries reasoning the preview can extract (#132477 / nekwo's note on #124031).
    if agent.tool_progress_callback:
        _relay_thinking(agent, content, assistant_message)

    # Incomplete <REASONING_SCRATCHPAD> (opened, never closed): the model ran out of
    # output tokens mid-reasoning — retry up to 2 times, then save as partial.
    if has_incomplete_scratchpad(content or ""):
        agent._incomplete_scratchpad_retries += 1
        agent._buffer_vprint("⚠️  Incomplete <REASONING_SCRATCHPAD> detected (opened but never closed)")
        if agent._incomplete_scratchpad_retries <= 2:
            agent._buffer_vprint(f"🔄 Retrying API call ({agent._incomplete_scratchpad_retries}/2)...")
            return _verdict("continue")  # don't add the broken message
        agent._flush_status_buffer()
        agent._vprint(f"{agent.log_prefix}❌ Max retries (2) for incomplete scratchpad. Saving as partial.", force=True, diagnostic=True)
        agent._incomplete_scratchpad_retries = 0
        rolled_back_messages = agent._get_messages_up_to_last_assistant(messages)
        _reset_read_dedup_caches(effective_task_id)
        agent._cleanup_task_resources(effective_task_id)
        agent._persist_session(messages, conversation_history)
        return _verdict("return", partial_result(
            rolled_back_messages, api_call_count, "Incomplete REASONING_SCRATCHPAD after 2 retries"
        ))
    agent._incomplete_scratchpad_retries = 0

    if agent.api_mode == "codex_responses" and finish_reason == REASONING_DEADLINE_EXCEEDED:
        return _verdict("return", end_turn_on_expired_deadline(
            agent, assistant_message, finish_reason, messages=messages,
            conversation_history=conversation_history, api_call_count=api_call_count, effective_task_id=effective_task_id,
        ))
    if (
        agent.api_mode == "codex_responses"
        and finish_reason == "incomplete"
        and _is_finished_empty_machinery_reply(agent, assistant_message, response, messages)
    ):
        # #139767's quiet exit, extended to the Codex shape of "empty": on an untrusted-completed
        # issuer a reasoning-only reply is marked incomplete, so the continuation below would
        # replay or nudge a machinery turn the model deliberately left unanswered, and the
        # re-asked model then speaks to the user unprompted. Settle it as a finished empty reply
        # so recover_empty_response ends the turn quietly (the codex route never promotes
        # reasoning to an answer: answer_in_reasoning_capability is chat_completions-only).
        finish_reason = "stop"
        assistant_message.finish_reason = "stop"
        agent._codex_incomplete_retries = 0
        agent._codex_reasoning_only_streak = 0
        return _verdict("fallthrough")
    if agent.api_mode == "codex_responses" and finish_reason == "incomplete":
        _codex_result = continue_codex_incomplete(
            agent, assistant_message, finish_reason, messages=messages,
            conversation_history=conversation_history, api_call_count=api_call_count,
            response=response,
        )
        if _codex_result is CODEX_FALLBACK_ACTIVATED:
            # ``prepare_iteration`` rebinds ``active_system_prompt`` on the next iteration
            # once it observes the mid-turn route transition.
            return _verdict("continue")
        if _codex_result is not None:
            return _verdict("return", _codex_result)
        return _verdict("continue")
    if hasattr(agent, "_codex_incomplete_retries"):
        agent._codex_incomplete_retries = 0
        agent._codex_reasoning_only_streak = 0
    return _verdict("fallthrough")
