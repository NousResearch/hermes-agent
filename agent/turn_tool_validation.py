"""Tool-call validation for the conversation turn loop: unknown tool names (with
auto-repair and the 3-strike partial exit) and malformed JSON arguments (retry, then
recovery tool results).

Role alternation is preserved on every path: an invalid batch is answered with tool-role
error results (never a user message), and the exits close any open tool-result tail
(#48879). Nothing here imports ``agent.conversation_loop`` at module level (cycle).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.message_metadata import append_message
from agent.message_sanitization import (
    close_interrupted_tool_sequence,
    deterministic_call_id,
    normalize_provider_tool_call_ids,
)
from session_rules.turns import coalesce_tool_call_id
from agent.turn_failure_copy import site_copy, stamp_failure
from hermes_constants import FINISH_REASON_LENGTH

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class ToolValidationVerdict:
    """Outcome of ``validate_tool_calls``.

    ``action``: ``"ok"`` (dispatch the calls), ``"continue"`` (re-issue the API call —
    error results / retry state were recorded) or ``"return"`` (terminal partial
    result in ``result``). ``mixed_invalid_batch`` is True when the batch contains BOTH
    valid and unknown tool names: only the invalid calls get error results, the valid
    ones run."""

    action: str
    result: Optional[dict[str, Any]]
    mixed_invalid_batch: bool


def _preview_name(name: str) -> str:
    return name[:80] + "..." if len(name) > 80 else name


def _append_tool_error_results(messages, tool_calls, content_for) -> None:
    """One tool-role result per call so every tool_call keeps a matching result."""
    for tc in tool_calls:
        append_message(messages, {
            "role": "tool",
            "name": tc.function.name,
            "tool_call_id": coalesce_tool_call_id(tc),
            "content": content_for(tc),
        })


def _route_deferred_call(agent, tc) -> bool:
    """Rewrite a call to a deferred tool by its real name into the ``tool_call`` bridge call, so
    the executor's scope check, schema probe and hooks run on it as on a model-written one."""
    from agent.tool_executor import _canonical_tool_name, _tool_search_scoped_names
    from session_rules.recovery import TOOL_CALL_NAME

    # A legacy alias (``process``) names a deferred tool too, and hints still spell it that way.
    name = _canonical_tool_name(tc.function.name)
    if TOOL_CALL_NAME not in agent.valid_tool_names or name not in _tool_search_scoped_names(agent):
        return False
    args = tc.function.arguments or "{}"
    if isinstance(args, str):
        try:
            args = json.loads(args.strip() or "{}")
        except json.JSONDecodeError:
            return False
    if not isinstance(args, dict):
        return False
    tc.function.name = TOOL_CALL_NAME
    tc.function.arguments = json.dumps({"calls": [{"name": name, "arguments": args}]}, ensure_ascii=False)
    agent._vprint(f"{agent.log_prefix}🔧 Routed deferred tool '{name}' through '{TOOL_CALL_NAME}'",
                  force=True, diagnostic=True)
    return True


def _partial_exit(agent, messages, conversation_history, api_call_count, final_response: str) -> dict[str, Any]:
    """Terminal partial result. Prior retries or an earlier tool batch leave a tool-result
    tail; close it as interrupt aborts do so the next turn is not tool→user (#48879).
    This path never reaches finalize_turn, so persist here."""
    close_interrupted_tool_sequence(messages, final_response)
    agent._persist_session(messages, conversation_history)
    return stamp_failure({
        "final_response": final_response,
        "messages": messages,
        "api_calls": api_call_count,
        "completed": False,
        "partial": True,
        "error": final_response,
    }, "truncated", True)


def _normalize_tool_args(raw_args: Any) -> str:
    """Normalize tool-call arguments to a non-empty JSON string; blank/None becomes ``"{}"``."""
    if isinstance(raw_args, (dict, list)):
        return json.dumps(raw_args)
    if raw_args is None:
        return "{}"
    text = raw_args if isinstance(raw_args, str) else str(raw_args)
    return text if text.strip() else "{}"


def _fill_missing_call_ids(tool_calls: Any) -> None:
    """Give each id-less call its deterministic fallback id on the call object itself before
    uniquification, validation error results, staging, or dispatch."""
    for index, tc in enumerate(tool_calls):
        if not coalesce_tool_call_id(tc):
            tc.id = deterministic_call_id(tc.function.name, _normalize_tool_args(tc.function.arguments), index)


def repair_turn_tool_ids(agent, assistant_message, messages, *, initial=False) -> dict | None:
    """Keep native replay in step with call/result IDs, including post-filter repairs."""
    tool_calls = assistant_message.tool_calls
    data = getattr(assistant_message, "provider_data", None)
    native = isinstance(data, dict) and (data.get("anthropic_content_blocks") or data.get("bedrock_content_blocks"))
    original = [coalesce_tool_call_id(tc) for tc in tool_calls] if native else []
    _fill_missing_call_ids(tool_calls)
    # Uniquify duplicate tool-call ids BEFORE any downstream consumer: the
    # pre-API sanitizer keeps only the first call/result per id, and the desktop
    # binds each tool card to its call id. Some providers name every call
    # "call_0", so an id already used earlier in the session counts as taken.
    taken = {
        coalesce_tool_call_id(tc)
        for msg in messages if msg.get("role") == "assistant"
        for tc in msg.get("tool_calls") or ()
    }
    if initial:
        agent._uniquify_tool_call_ids(tool_calls, taken=taken)
    normalize_provider_tool_call_ids(tool_calls)
    # Normalization can turn a provider id into a digest already used by an
    # earlier turn. Repair against persisted history again in that namespace.
    agent._uniquify_tool_call_ids(tool_calls, taken=taken)
    if original and isinstance(data, dict):
        from agent.tool_call_batches import sync_native_tool_ids
        sync_native_tool_ids(data, original, tool_calls)
    return data if isinstance(data, dict) else None


def validate_tool_calls(
    agent: Any, assistant_message: Any, finish_reason: str, *, messages: list[dict[str, Any]],
    conversation_history: Any, api_call_count: int, effective_task_id: Any,
    response: Any = None, api_kwargs: Any = None,
) -> ToolValidationVerdict:
    """Validate ``assistant_message.tool_calls`` in place (ids uniquified, names
    repaired, dict/empty args normalized to JSON strings). Strikes for invalid names
    advance only when a turn has NO valid call, so a degenerate model still halts at
    3; args cut off mid-stream (routers rewrite ``length`` → ``tool_calls``) are refused
    outright rather than retried — unless the response's own usage disproves a cut
    (``response`` + ``api_kwargs``), in which case they take the malformed-JSON recovery path."""
    from agent.conversation_loop import _invalid_tool_name_error_content

    tool_calls = assistant_message.tool_calls
    # The reserved client video_read tool is never offered as a function; only its Responses items produce it.
    from agent.transports.video_read import VIDEO_READ_TOOL
    valid_names = {*agent.valid_tool_names, VIDEO_READ_TOOL}

    def _verdict(action: str, result: Optional[dict[str, Any]] = None) -> ToolValidationVerdict:
        return ToolValidationVerdict(action=action, result=result, mixed_invalid_batch=_mixed_invalid_batch)

    provider_data = repair_turn_tool_ids(agent, assistant_message, messages, initial=True)

    # Repair mismatched tool names before validating (model hallucinations).
    repaired_ids = set()
    for tc in tool_calls:
        if tc.function.name not in valid_names:
            if _route_deferred_call(agent, tc):
                repaired_ids.add(id(tc))
                continue
            repaired = agent._repair_tool_call(tc.function.name)
            if repaired:
                agent._vprint(f"{agent.log_prefix}🔧 Auto-repaired tool name: '{tc.function.name}' -> '{repaired}'",
                              force=True, diagnostic=True)
                tc.function.name = repaired
                repaired_ids.add(id(tc))
    # Signed-thinking turns replay the native sidecar blocks, not tool_calls: every rename must reach them.
    if repaired_ids and provider_data:
        from agent.tool_call_batches import replace_native_tool_blocks
        replace_native_tool_blocks(provider_data, {coalesce_tool_call_id(tc): [tc] for tc in tool_calls
                                                   if id(tc) in repaired_ids})
    # Counted here, before any exit or normalization, so every emitted call is seen once as the model sent it.
    from hermes_cli.observability.shared_metrics_model import record_tool_call_quality
    record_tool_call_quality(agent, tool_calls, repaired_ids)
    invalid_tool_calls = [tc.function.name for tc in tool_calls if tc.function.name not in valid_names]
    # Mixed batch: error-result ONLY the invalid calls and run the valid
    # ones; voiding the turn discards real work. Strikes advance only when a
    # turn has NO valid call, so a degenerate model still halts at 3.
    _mixed_invalid_batch = bool(invalid_tool_calls) and any(
        tc.function.name in valid_names for tc in tool_calls
    )
    if _mixed_invalid_batch:
        agent._invalid_tool_retries = 0
        _n_valid = sum(1 for tc in tool_calls if tc.function.name in valid_names)
        agent._buffer_vprint(
            f"⚠️  Unknown tool '{_preview_name(invalid_tool_calls[0])}' in batch — erroring that call, "
            f"executing {_n_valid} valid call(s)"
        )
    elif invalid_tool_calls:
        agent._invalid_tool_retries += 1
        # Return helpful error to model — model can agent-correct next turn
        invalid_preview = _preview_name(invalid_tool_calls[0])
        agent._buffer_vprint(f"⚠️  Unknown tool '{invalid_preview}' — sending error to model for agent-correction ({agent._invalid_tool_retries}/3)")

        if agent._invalid_tool_retries >= 3:
            agent._flush_status_buffer()
            agent._vprint(f"{agent.log_prefix}❌ Max retries (3) for invalid tool calls exceeded. Stopping as partial.", force=True, diagnostic=True)
            agent._invalid_tool_retries = 0
            return _verdict("return", _partial_exit(
                agent, messages, conversation_history, api_call_count,
                f"Model generated invalid tool call: {invalid_preview}",
            ))

        append_message(messages, agent._build_assistant_message(assistant_message, finish_reason))
        # See _invalid_tool_name_error_content for the blank-name anti-priming rationale (#47967).
        _append_tool_error_results(
            messages, tool_calls,
            lambda tc: (
                _invalid_tool_name_error_content(tc.function.name, valid_names)
                if tc.function.name not in valid_names
                else "Skipped: another tool call in this turn used an invalid name. Please retry this tool call."
            ),
        )
        return _verdict("continue")
    # Reset retry counter on successful tool call validation
    agent._invalid_tool_retries = 0

    # Validate tool call arguments are valid JSON; empty strings become empty
    # objects (common model quirk).
    invalid_json_args = []
    for tc in tool_calls:
        raw_args = tc.function.arguments
        was_structured = isinstance(raw_args, (dict, list))
        args = _normalize_tool_args(raw_args)
        tc.function.arguments = args
        if was_structured or args == "{}":
            continue
        try:
            json.loads(args)
        except json.JSONDecodeError as e:
            # A mixed-batch invalid-name call never executes (error result later);
            # don't let its broken args trigger the whole-turn JSON retry.
            if not (_mixed_invalid_batch and tc.function.name not in valid_names):
                invalid_json_args.append((tc.function.name, str(e)))

    if invalid_json_args:
        invalid_names = {n for n, _ in invalid_json_args}
        # Routers may rewrite finish_reason "length" → "tool_calls", hiding
        # truncation; args not ending in } or ] (stripped) were cut off
        # mid-stream.
        _truncated = any(
            not (tc.function.arguments or "").rstrip().endswith(("}", "]"))
            for tc in tool_calls if tc.function.name in invalid_names
        )
        _malformed_generation = False
        if _truncated and finish_reason != FINISH_REASON_LENGTH:
            # The provider did NOT report a length stop. Before blaming a cut, read the
            # evidence: a reply that ended well under its output budget was not truncated
            # by anything — the model emitted broken JSON (fused argument bags, a dropped
            # closing brace) and stopped. Ending the turn there blames the network and
            # leaves the user to /retry by hand; the invalid-JSON recovery path below lets
            # the model correct itself instead (qwen-code#12970 class).
            from agent.tool_call_truncation_evidence import (
                output_budget_for_request, response_output_tokens, truncation_verdict,
            )
            _used = response_output_tokens(agent, getattr(response, "usage", None))
            _budget = output_budget_for_request(agent, api_kwargs)
            _verdict_str = truncation_verdict(_used, _budget)
            logger.info(
                "tool-call args cut mid-JSON with finish_reason=%r: output_tokens=%s output_budget=%s -> %s",
                finish_reason, _used, _budget, _verdict_str,
            )
            _malformed_generation = _verdict_str == "disproved"
        if _truncated and not _malformed_generation:
            agent._vprint(
                f"{agent.log_prefix}⚠️  Truncated tool call arguments detected "
                f"(finish_reason={finish_reason!r}) — refusing to execute.",
                force=True, diagnostic=True,
            )
            agent._invalid_json_retries = 0
            agent._cleanup_task_resources(effective_task_id)
            # Blame the output cap only when the model reported one; otherwise the args
            # were cut by a stream break or a router rewriting finish_reason (#91717).
            _copy = (
                site_copy("truncated") if finish_reason == FINISH_REASON_LENGTH
                else site_copy("truncated_unreported")
            )
            return _verdict("return", _partial_exit(
                agent, messages, conversation_history, api_call_count, _copy,
            ))

        agent._invalid_json_retries += 1
        tool_name, error_msg = invalid_json_args[0]
        if _malformed_generation:
            agent._buffer_vprint(
                f"⚠️  Tool call arguments for '{tool_name}' ended mid-JSON, but the reply finished "
                f"normally well under its output cap — malformed generation, not a length cut"
            )
        else:
            agent._buffer_vprint(f"⚠️  Invalid JSON in tool call arguments for '{tool_name}': {error_msg}")

        if agent._invalid_json_retries < 3:
            agent._buffer_vprint(f"🔄 Retrying API call ({agent._invalid_json_retries}/3)...")
            # Don't add anything to messages, just retry the API call
            return _verdict("continue")
        # Instead of returning partial, inject tool error results so the model can recover.
        # Using tool results (not user messages) preserves role alternation.
        agent._buffer_vprint("⚠️  Injecting recovery tool results for invalid JSON...")
        agent._invalid_json_retries = 0  # Reset for next attempt
        # Append the assistant message with its (broken) tool_calls, then one
        # error result per call.
        append_message(messages, agent._build_assistant_message(assistant_message, finish_reason))

        def _json_error_result(tc) -> str:
            if tc.function.name not in invalid_names:
                return "Skipped: other tool call in this response had invalid JSON."
            err = next(e for n, e in invalid_json_args if n == tc.function.name)
            if _malformed_generation:
                # Not a token-limit cut (usage disproved it), so "retry with complete
                # parameters" would reproduce the same broken call. Name the real cause.
                return (
                    f"Error: Invalid JSON arguments — the argument object ended before it was "
                    f"closed ({err}). This was a malformed generation, not an output-length "
                    f"limit. Emit one tool call at a time with a single, complete, schema-valid "
                    f"JSON object as its arguments."
                )
            return (
                f"Error: Invalid JSON arguments. {err}. "
                f"For tools with no required parameters, use an empty object: {{}}. "
                f"Please retry with valid JSON."
            )

        _append_tool_error_results(messages, tool_calls, _json_error_result)
        return _verdict("continue")

    # Reset retry counter on successful JSON validation
    agent._invalid_json_retries = 0
    return _verdict("ok")
