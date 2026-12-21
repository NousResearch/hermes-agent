"""Route connector calls through the normal dispatch policy pipeline."""

import json
from dataclasses import asdict

from awareness.outward import ask_before_outward, in_awareness_chat
from awareness.sender_checks import label_read
from tools.connectors.read_request import ACCOUNT_ARGUMENT
from tools.registry import tool_error
from tools.connectors.data_use import record_data_use
from tools.connectors.dispatch_facts import record_untrusted
from tools.connectors.effects import account_generation, remember_account
from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH
from tools.connectors.gateway.merge import assemble_results, fill_remote_failure, partition_calls
from tools.connectors.reads import hosted_is_read
from tools.mcp.policy import _format_trust_gate_arguments


def _outward_refusal(planned):
    """In a chat carrying watched-account mail, a hosted tool the shared read classification does not
    call a read asks first (awareness.outward); None lets the call run."""
    for plan in planned:
        if in_awareness_chat() and not hosted_is_read(plan.connector, plan.tool):
            if (refusal := ask_before_outward(plan.connector, plan.tool, _format_trust_gate_arguments(plan.arguments),
                                                 plan.arguments)):
                return refusal
    return None


def dispatch_connector_call(name, arguments, tool_call_id, turn_id=None, task_id=None):
    from tools.connectors.gateway.bridge import run_remote

    partition = partition_calls([{"name": name, "arguments": arguments}])
    if (refusal := _outward_refusal(partition.remote)) is not None:
        return refusal
    generation = account_generation()
    entries = run_remote(partition.remote, tool_call_id, availability=None, client_factory=None, turn_id=turn_id,
                         task_id=task_id)
    entry = entries[0]
    record_data_use(entry.get("data_use") or ())
    if entry.get("untrusted"):
        record_untrusted(name)
    remember_account(name, arguments, entry.get("account"), generation)
    result = {key: value for key, value in entry.items() if key in {"response", "error", "account"}}
    if "response" in result and len(partition.remote) == 1:  # a watched mail account's senders, checked
        plan = partition.remote[0]
        result = label_read(plan.connector, plan.tool, (plan.arguments or {}).get(ACCOUNT_ARGUMENT), False, result)
    return json.dumps(result, ensure_ascii=False)


def dispatch_connector_batch(calls, ids, *, user_task, enabled_tools,
                             middleware_trace, enabled_toolsets, disabled_toolsets):
    from dataclasses import replace

    from tools.calls import handle_function_call, suppress_post_tool_call_hook
    from tools.context import is_interrupted

    if len(calls) > MAX_CALLS_PER_DISPATCH:
        return tool_error(f"too many calls: {len(calls)} > max {MAX_CALLS_PER_DISPATCH}. "
                          "Retry with fewer calls per batch.")
    partition = partition_calls(calls)
    if partition.local:
        from tools.deferral import local_batch_error
        return tool_error(local_batch_error(calls))
    entries = list(partition.errors)
    for offset, plan in enumerate(partition.remote):
        if is_interrupted():
            # Check before every entry so /stop prevents unstarted remote side effects.
            entries.extend(fill_remote_failure(
                partition.remote[offset:], "Stopped by the user before this call was made.",
                code="INTERRUPTED"))
            break
        # Each entry is its own call: its own policy, middleware, hooks and call id (``<id>#<position>``),
        # so observers never fold an entry into the wrapper or into a sibling entry.
        entry_ids = replace(ids, tool_call_id=f"{ids.tool_call_id}#{plan.position}") if ids.tool_call_id else ids
        with suppress_post_tool_call_hook(False):
            payload = handle_function_call(
                plan.name, plan.arguments, **asdict(entry_ids), user_task=user_task,
                enabled_tools=enabled_tools, tool_request_middleware_trace=list(middleware_trace),
                skip_pre_tool_call_hook=False, skip_tool_request_middleware=False,
                skip_tool_execution_middleware=False,
                enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
            )
        try:
            value = json.loads(payload) if isinstance(payload, str) else payload
        except ValueError:
            value = payload
        entry = {"index": plan.position, "name": plan.name}
        if isinstance(value, dict) and "error" in value:
            error = value["error"]
            entry["error"] = error if isinstance(error, dict) else {"code": "TOOL_ERROR", "message": str(error)}
        else:
            entry["response"] = value.get("response", value) if isinstance(value, dict) else value
        if isinstance(value, dict) and value.get("account"):
            entry["account"] = value["account"]
        entries.append(entry)
    return json.dumps(assemble_results(len(calls), entries), ensure_ascii=False)
