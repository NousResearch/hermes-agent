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
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent import turn_retry_receipt
from agent.message_metadata import append_message
from agent.message_sanitization import (
    _set_provider_tool_id,
    _tc_field,
    close_interrupted_tool_sequence,
    deterministic_call_id,
    normalize_provider_tool_call_ids,
)
from tools.results import tool_may_have_side_effect
from session_rules.turns import coalesce_tool_call_id
from agent.turn_failure_copy import site_copy, stamp_failure
from agent.turn_surface_tools import request_tool_names
from hermes_constants import FINISH_REASON_LENGTH
from session_rules.tool_call_entries import is_no_arguments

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


def _invalid_json_error(err: str, tool_name: str = "") -> str:
    target = f" for '{tool_name}'" if tool_name else ""
    return (
        f"Error: Invalid JSON arguments{target}. {err}. "
        f"For tools with no required parameters, use an empty object: {{}}. "
        f"Please retry with valid JSON."
    )


def _route_deferred_call(agent, tc) -> bool:
    """Rewrite a call to a deferred tool by its real name into the ``tool_call`` bridge call, so
    the executor's scope check, schema probe and hooks run on it as on a model-written one."""
    from agent.tool_executor import _canonical_tool_name, _tool_search_scoped_names
    from session_rules.tool_call_entries import TOOL_CALL_NAME

    # A legacy alias (``process``) names a deferred tool too, and hints still spell it that way.
    name = _canonical_tool_name(tc.function.name)
    if TOOL_CALL_NAME not in agent.valid_tool_names or name not in _tool_search_scoped_names(agent):
        return False
    args = "{}" if is_no_arguments(tc.function.arguments) else tc.function.arguments
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return False
    if not isinstance(args, dict):
        return False
    tc.function.name = TOOL_CALL_NAME
    tc.function.arguments = json.dumps({"calls": [{"name": name, "arguments": args}]}, ensure_ascii=False)
    agent._vprint(f"{agent.log_prefix}🔧 Routed deferred tool '{name}' through '{TOOL_CALL_NAME}'",
                  force=True, diagnostic=True)
    return True


# Recovery rounds (3 silent retries, then error results for the model) a turn may spend on
# tool arguments that are not a JSON object before it ends: 2 rounds = 9 model responses,
# where an unbounded loop ran the whole iteration budget (~500 calls, #125368).
_MAX_MALFORMED_ARGS_RECOVERIES = 2


def _partial_exit(agent, messages, conversation_history, api_call_count, final_response: str,
                  reason: str = "truncated", retryable: bool = True) -> dict[str, Any]:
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
    }, reason, retryable)


def _normalize_tool_args(raw_args: Any) -> str:
    """Normalize tool-call arguments to a non-empty JSON string; blank, None and JSON null become ``"{}"``."""
    if isinstance(raw_args, (dict, list)):
        return json.dumps(raw_args)
    if is_no_arguments(raw_args):
        return "{}"
    return raw_args if isinstance(raw_args, str) else str(raw_args)


def _fill_missing_call_ids(tool_calls: Any) -> None:
    """Give each id-less call its deterministic fallback id on the call object itself before
    uniquification, validation error results, staging, or dispatch."""
    for index, tc in enumerate(tool_calls):
        if not coalesce_tool_call_id(tc):
            tc.id = deterministic_call_id(tc.function.name, _normalize_tool_args(tc.function.arguments), index)


def _nonce_delegate_ids(tool_calls: Any) -> None:
    """Assign a fresh random suffix to delegate_task calls when lineage cannot be verified,
    updating both composite id and Responses/Codex call_id via _set_provider_tool_id."""
    for tc in tool_calls:
        if tc.function.name != "delegate_task":
            continue
        cid = coalesce_tool_call_id(tc)
        new_id = f"{cid}_{uuid.uuid4().hex[:8]}"
        old = _tc_field(tc, "id")
        _set_provider_tool_id(
            tc, "id",
            f"{new_id}|{old.split('|', 1)[1]}" if isinstance(old, str) and "|" in old else new_id,
        )
        if _tc_field(tc, "call_id"):
            _set_provider_tool_id(tc, "call_id", new_id)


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
    # A delegate_task request id holding a receipt is taken too, even once compression dropped its call.
    from agent.subagents.dispatch_receipts import held_request_ids
    held = held_request_ids(agent, tool_calls)
    lineage_unavailable = held is None
    if held:
        taken |= held
    if initial:
        agent._uniquify_tool_call_ids(tool_calls, taken=taken)
    normalize_provider_tool_call_ids(tool_calls)
    # Normalization or uniquification can produce a candidate id that is also held by a
    # compressed-away receipt; loop until every emitted delegate_task id is unused.
    agent._uniquify_tool_call_ids(tool_calls, taken=taken)
    if lineage_unavailable:
        _nonce_delegate_ids(tool_calls)
    else:
        while True:
            extra_held = held_request_ids(agent, tool_calls)
            if extra_held is None:
                _nonce_delegate_ids(tool_calls)
                break
            extra = extra_held - taken
            if not extra:
                break
            taken |= extra
            agent._uniquify_tool_call_ids(tool_calls, taken=taken)
    if original and isinstance(data, dict):
        from agent.tool_call_batches import sync_native_tool_ids
        sync_native_tool_ids(data, original, tool_calls)
    return data if isinstance(data, dict) else None


def _recover_invalid_json_args(
    agent: Any, assistant_message: Any, finish_reason: str,
    invalid_json_args: dict[str, str], undecodable_ids: set[str], valid_names: set[str], *,
    messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int, effective_task_id: Any,
) -> tuple[str, Optional[dict[str, Any]]]:
    """``(action, result)`` for a batch with invalid arguments: refuse cut-off args, keep
    read-only siblings, retry silently, answer with error results, or end the turn once the
    recovery rounds are spent."""
    tool_calls = assistant_message.tool_calls
    malformed = [tc for tc in tool_calls if coalesce_tool_call_id(tc) in invalid_json_args]
    # Routers may rewrite finish_reason "length" → "tool_calls", hiding
    # truncation; undecodable args not ending in } or ] (stripped) were cut off
    # mid-stream.
    _truncated = any(
        not (tc.function.arguments or "").rstrip().endswith(("}", "]"))
        for tc in malformed if coalesce_tool_call_id(tc) in undecodable_ids
    )
    if _truncated:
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
        return "return", _partial_exit(
            agent, messages, conversation_history, api_call_count, _copy,
        )

    tool_name, error_msg = malformed[0].function.name, invalid_json_args[coalesce_tool_call_id(malformed[0])]
    agent._buffer_vprint(f"⚠️  Invalid JSON in tool call arguments for '{tool_name}': {error_msg}")

    # A fully received answer whose well-formed siblings are all no-effect reads keeps
    # them: dispatch the batch as emitted, so the reads run once and the executor answers
    # each broken call in place, by its own id, without running it. Any sibling that may
    # have a side effect keeps the whole-answer retry, so nothing runs from that answer.
    from agent.inline_tool_executors import is_context_engine_tool, is_memory_provider_tool
    runnable = [tc for tc in tool_calls
                if coalesce_tool_call_id(tc) not in invalid_json_args and tc.function.name in valid_names]
    if (finish_reason != FINISH_REASON_LENGTH and runnable
            and not any(
                tool_may_have_side_effect(tc.function.name)
                or is_context_engine_tool(agent, tc.function.name)
                or is_memory_provider_tool(agent, tc.function.name)
                for tc in runnable
            )):
        agent._invalid_json_retries = 0
        agent._malformed_args_recoveries = 0
        turn_retry_receipt.resolve(agent, "invalid_tool_args", turn_retry_receipt.REPAIRED)
        agent._buffer_vprint(
            f"⚠️  Not running {len(malformed)} call(s) with invalid JSON; executing {len(runnable)} read(s)"
        )
        return "ok", None

    agent._invalid_json_retries += 1
    exhausted_now = (
        agent._invalid_json_retries >= 3
        and agent._malformed_args_recoveries >= _MAX_MALFORMED_ARGS_RECOVERIES
    )
    # Silent retries and the final exhausted response are never appended to history.
    turn_retry_receipt.note_attempt(
        agent, "invalid_tool_args", response_text=assistant_message.content,
        discarded=agent._invalid_json_retries < 3 or exhausted_now,
    )

    if agent._invalid_json_retries < 3:
        agent._buffer_vprint(f"🔄 Retrying API call ({agent._invalid_json_retries}/3)...")
        # Don't add anything to messages, just retry the API call
        return "continue", None
    agent._invalid_json_retries = 0  # Reset for next attempt
    if agent._malformed_args_recoveries >= _MAX_MALFORMED_ARGS_RECOVERIES:
        # The model had its error results twice and still cannot produce a JSON object:
        # end the turn with a typed failure, not a loop until the iteration budget is gone.
        agent._flush_status_buffer()
        agent._vprint(
            f"{agent.log_prefix}❌ Tool-call arguments still invalid after "
            f"{_MAX_MALFORMED_ARGS_RECOVERIES} recovery rounds this turn. Stopping.",
            force=True, diagnostic=True,
        )
        # Health-walk line: bounded-retry exhaustion (#125368). The retry budget is turn-wide, so
        # the turn — not the last response's first malformed call — is what was exhausted; the
        # first offender of that response is named as context only.
        logger.warning(
            "Retry budget exhausted this turn: tool-call arguments still invalid after %d recovery rounds "
            "(first malformed call of the last response: '%s' — %s) — ending the turn with malformed_tool_call",
            _MAX_MALFORMED_ARGS_RECOVERIES, tool_name, error_msg,
        )
        agent._malformed_args_recoveries = 0
        agent._cleanup_task_resources(effective_task_id)
        turn_retry_receipt.resolve(agent, "invalid_tool_args", turn_retry_receipt.EXHAUSTED)
        return "return", _partial_exit(
            agent, messages, conversation_history, api_call_count,
            site_copy("malformed_tool_call", model=agent.model), "malformed_tool_call", False,
        )
    agent._malformed_args_recoveries += 1
    # Instead of returning partial, inject tool error results so the model can recover.
    # Using tool results (not user messages) preserves role alternation.
    agent._buffer_vprint("⚠️  Injecting recovery tool results for invalid JSON...")
    # Health-walk line: the shape gate rejecting a call, with the complaint the model receives.
    logger.warning(
        "Gate rejected tool-call arguments for '%s' (recovery round %d/%d): %s — error result sent back to the model",
        tool_name, agent._malformed_args_recoveries, _MAX_MALFORMED_ARGS_RECOVERIES, error_msg,
    )
    # Append the assistant message with its (broken) tool_calls, then one
    # error result per call.
    append_message(messages, agent._build_assistant_message(assistant_message, finish_reason))

    def _json_error_result(tc) -> str:
        err = invalid_json_args.get(coalesce_tool_call_id(tc))
        if err is None:
            return "Skipped: other tool call in this response had invalid JSON."
        return _invalid_json_error(err, tc.function.name)

    _append_tool_error_results(messages, tool_calls, _json_error_result)
    return "continue", None


def validate_tool_calls(
    agent: Any, assistant_message: Any, finish_reason: str, *, messages: list[dict[str, Any]],
    conversation_history: Any, api_call_count: int, effective_task_id: Any,
) -> ToolValidationVerdict:
    """Validate ``assistant_message.tool_calls`` in place (ids uniquified, names
    repaired, dict/empty args normalized to JSON strings). Strikes for invalid names
    advance only when a turn has NO valid call, so a degenerate model still halts at
    3; args cut off mid-stream (routers rewrite ``length`` → ``tool_calls``) are refused
    outright rather than retried."""
    from agent.conversation_loop import _invalid_tool_name_error_content

    tool_calls = assistant_message.tool_calls
    # A response reached validation, so any provider retry wait before it paid off.
    turn_retry_receipt.resolve(agent, "provider_delay", turn_retry_receipt.REPAIRED)
    # The reserved client video_read tool is never offered as a function; only its Responses items produce it.
    from agent.transports.video_read import VIDEO_READ_TOOL
    valid_names = {*request_tool_names(agent, agent.valid_tool_names), VIDEO_READ_TOOL}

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
        turn_retry_receipt.resolve(agent, "invalid_tool_name", turn_retry_receipt.REPAIRED)
        _n_valid = sum(1 for tc in tool_calls if tc.function.name in valid_names)
        agent._buffer_vprint(
            f"⚠️  Unknown tool '{_preview_name(invalid_tool_calls[0])}' in batch — erroring that call, "
            f"executing {_n_valid} valid call(s)"
        )
    elif invalid_tool_calls:
        agent._invalid_tool_retries += 1
        turn_retry_receipt.note_attempt(agent, "invalid_tool_name")
        # Return helpful error to model — model can agent-correct next turn
        invalid_preview = _preview_name(invalid_tool_calls[0])
        agent._buffer_vprint(f"⚠️  Unknown tool '{invalid_preview}' — sending error to model for agent-correction ({agent._invalid_tool_retries}/3)")

        if agent._invalid_tool_retries >= 3:
            agent._flush_status_buffer()
            agent._vprint(f"{agent.log_prefix}❌ Max retries (3) for invalid tool calls exceeded. Stopping as partial.", force=True, diagnostic=True)
            agent._invalid_tool_retries = 0
            turn_retry_receipt.resolve(agent, "invalid_tool_name", turn_retry_receipt.EXHAUSTED)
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
    turn_retry_receipt.resolve(agent, "invalid_tool_name", turn_retry_receipt.REPAIRED)

    # Validate tool call arguments are valid JSON; empty strings become empty
    # objects (common model quirk).
    # Keyed by call id (unique after the uniquify above), never by tool name: two calls
    # may share a name while only one carries broken arguments.
    invalid_json_args: dict[str, str] = {}
    undecodable_ids: set[str] = set()
    for tc in tool_calls:
        raw_args = tc.function.arguments
        args = _normalize_tool_args(raw_args)
        tc.function.arguments = args
        # A structured list is serialized above and then refused below as a non-object.
        if isinstance(raw_args, dict) or args == "{}":
            continue
        # A mixed-batch invalid-name call never executes (error result later);
        # don't let its broken args trigger the whole-turn JSON retry.
        if _mixed_invalid_batch and tc.function.name not in valid_names:
            continue
        cid = coalesce_tool_call_id(tc)
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError as e:
            invalid_json_args[cid] = str(e)
            undecodable_ids.add(cid)
            continue
        # Valid JSON that is not an object (`[]`, `1`, `"x"`) is refused by the executor too;
        # route it through the same bounded retry instead of an unbounded error-result loop.
        if not isinstance(parsed, dict):
            invalid_json_args[cid] = f"arguments must be a JSON object, got {type(parsed).__name__}"

    if invalid_json_args:
        return _verdict(*_recover_invalid_json_args(
            agent, assistant_message, finish_reason, invalid_json_args, undecodable_ids, valid_names,
            messages=messages, conversation_history=conversation_history, api_call_count=api_call_count,
            effective_task_id=effective_task_id,
        ))

    # Reset retry counters on successful JSON validation
    agent._invalid_json_retries = 0
    agent._malformed_args_recoveries = 0
    turn_retry_receipt.resolve(agent, "invalid_tool_args", turn_retry_receipt.REPAIRED)
    return _verdict("ok")
