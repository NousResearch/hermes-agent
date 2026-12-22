"""One model tool call from start to finish: repair the arguments, run the hooks and middleware, bind the
approval ids, run the handler, transform the result.

``handle_function_call`` is the entry every caller uses (the agent loop, execute_code, the MCP bridge,
connector batches). The three Tool Search bridge tools are caught here by name. Argument repair is
``tools.arg_coercion``: the inline executors import it without loading the tools.
"""

import copy
import importlib
import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict
from typing import Any, Optional
from uuid import uuid4

from approval.tool_policy import tool_policy_block
from session_rules.recovery import LEGACY_TOOL_ALIASES as _LEGACY_TOOL_ALIASES, normalize_tool_call_entries
from tools import context as tool_context, schemas
from tools.arg_coercion import coerce_tool_args
from tools.connectors.effects import ApprovalSnapshot, approvals_checked, enforced
from tools.context import CallIds
from tools.registry import registry, tool_error
from tools.results import _sanitize_tool_error
from tools.toolsets import _select_tool_names
from tools.user_device.dispatch import device_dispatch


def _legacy_parked_mcp_tool_selected(
    _tool_name: str,
    _server_name: str,
    _enabled_toolsets: Optional[list[str]],
    _disabled_toolsets: Optional[list[str]],
) -> bool:
    """Fail closed: parked-MCP revival stays disabled in a v0.23.6 process until restart."""
    return False


# v0.23.6 processes cache tools.toolsets at boot before is_parked_mcp_tool_selected existed.
is_parked_mcp_tool_selected = getattr(
    importlib.import_module("tools.toolsets"),
    "is_parked_mcp_tool_selected",
    _legacy_parked_mcp_tool_selected,
)

logger = logging.getLogger(__name__)


_post_tool_call_hook_suppressed: ContextVar[bool] = ContextVar("post_tool_call_hook_suppressed", default=False)
_validate_deferred_after_revival: ContextVar[bool] = ContextVar("validate_deferred_after_revival", default=False)


@contextmanager
def suppress_post_tool_call_hook(suppressed: bool = True):
    """Let an outer executor own the terminal post-tool event. ``suppressed=False`` re-enables it
    inside such a block, for calls that are their own (each entry of a connector batch)."""
    token = _post_tool_call_hook_suppressed.set(suppressed)
    try:
        yield
    finally:
        _post_tool_call_hook_suppressed.reset(token)


# Intercepted by the agent loop (need agent-level state); dispatch returns a stub error.
_AGENT_LOOP_TOOLS = {"todo_list", "memory", "session_search", "delegate_task"}


# Legacy tool-name aliases imported from session_rules.recovery above (name pinned by model_tools facade).


_READ_SEARCH_TOOLS = {"read_file", "search_files"}


def _tool_result_observer_fields(tool_name: str, result: Any) -> tuple[str, Optional[str], Optional[str]]:
    """Derive (status, error_type, error_message) from a tool result for observer hooks."""
    try:
        parsed_result = json.loads(result) if isinstance(result, str) else result
        if isinstance(parsed_result, dict) and parsed_result.get("error"):
            return "error", "tool_error", str(parsed_result.get("error"))
    except Exception:
        pass
    try:
        from agent.display import _detect_tool_failure
        failed, suffix = _detect_tool_failure(tool_name, result)
        if failed:
            return "error", "tool_error", suffix.strip().strip("[]") or None
    except Exception:
        pass
    return "ok", None, None


def _emit_on_tool_start_hook(
    *, function_name: str, function_args: dict[str, Any], ids: CallIds,
    middleware_trace: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Emit the non-blocking ``on_tool_start`` observer hook right after authorization (fail-open)."""
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook  # health: allow PLC0415 -- keep hermes_cli.lifecycle lazy, matching _emit_post_tool_call_hook
        if not has_hook("on_tool_start"):
            return
        invoke_hook(
            "on_tool_start", tool_name=function_name, args=function_args,
            **ids.hook_kwargs(), middleware_trace=list(middleware_trace or []),
        )
    except Exception as _hook_err:  # health: allow BLE001 -- fail-open observer must never block tool execution
        logger.debug("on_tool_start hook error: %s", _hook_err)


def _emit_post_tool_call_hook(
    *, function_name: str, function_args: dict[str, Any], result: Any,
    task_id: Optional[str] = None, session_id: Optional[str] = None, tool_call_id: Optional[str] = None,
    turn_id: Optional[str] = None, api_request_id: Optional[str] = None, duration_ms: int = 0,
    status: Optional[str] = None, error_type: Optional[str] = None, error_message: Optional[str] = None,
    middleware_trace: Optional[list[dict[str, Any]]] = None, conversation_id: Optional[str] = None,
    cancellation: Optional[dict[str, str]] = None,
) -> None:
    """Emit the ``post_tool_call`` observer hook; gated on has_hook, and ok/error
    fields are derived from the result only past that gate when status is None.
    ``cancellation`` (``{issuer, phase}``) records a stop, deadline, or skip after a failed save."""
    if _post_tool_call_hook_suppressed.get():
        return
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if not has_hook("post_tool_call"):
            return
        if status is None:
            status, error_type, error_message = _tool_result_observer_fields(function_name, result)
        invoke_hook(
            "post_tool_call", tool_name=function_name, args=function_args, result=result,
            **CallIds(task_id, session_id, tool_call_id, turn_id, api_request_id, conversation_id).hook_kwargs(),
            duration_ms=duration_ms, status=status, error_type=error_type, error_message=error_message,
            middleware_trace=list(middleware_trace or []),
            **({"cancellation": dict(cancellation)} if cancellation else {}),
        )
    except Exception as _hook_err:
        logger.debug("post_tool_call hook error: %s", _hook_err)


def _execute_code_tool_names(enabled_tools: list[str], enabled_toolsets: Optional[list[str]],
                             disabled_toolsets: Optional[list[str]]) -> list[str]:
    """Tools an execute_code script may import: the session's direct tools plus, when its
    tool_call bridge is live, every deferred tool that bridge reaches. The execute_code
    description is built before Tool Search deferral, so it already lists them (#161857)."""
    if "tool_call" not in enabled_tools:
        return enabled_tools
    from tools import deferral as ts
    reachable = ts.scoped_deferrable_names(schemas.get_tool_definitions(
        enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
        quiet_mode=True, skip_tool_search_assembly=True) or [])
    return sorted(set(enabled_tools) | reachable)


def _resolve_parked_bridge_call(
    ts: Any,
    args: dict[str, Any],
    enabled_toolsets: Optional[list[str]],
    disabled_toolsets: Optional[list[str]],
):
    """Read-only bridge resolution for a parked MCP tool (no reconnect).

    Returns ``None`` when *args* does not name a parked MCP tool in scope, ``(error, None)``
    when hosted or session toolset policy blocks it, or ``(None, (name, raw_args))`` to hand
    off to ``handle_function_call`` so hooks and approval middleware run before revival.
    """
    entries, parse_err = normalize_tool_call_entries(args)
    if parse_err or len(entries) != 1:
        return None
    name = entries[0]["name"]
    if not isinstance(name, str) or not name.startswith("mcp__"):
        return None
    from tools.mcp.manager import lookup_parked_mcp_tool  # health: allow PLC0415 -- keep MCP runtime lazy on non-MCP calls
    server_name = lookup_parked_mcp_tool(name)
    if server_name is None:
        return None
    if refusal := tool_context.hosted_tool_refusal(name):
        return tool_error(refusal), None
    if not is_parked_mcp_tool_selected(name, server_name, enabled_toolsets, disabled_toolsets):
        return tool_error(ts.scope_block_reason(name)), None
    return None, (name, entries[0]["arguments"], True)


def _dispatch_bridge_tool(function_name: str, function_args: dict[str, Any],
                          enabled_toolsets: Optional[list[str]], disabled_toolsets: Optional[list[str]],
                          ids: Optional[CallIds] = None):
    """Handle a Tool Search bridge call (tool_search / tool_describe / tool_call).

    None when *function_name* is not a bridge tool; ``(result, None)`` for a
    finished catalog read or error; ``(None, (name, args))`` when a validated
    tool_call should be re-dispatched as the real tool.
    """
    try:
        from tools import deferral as ts
    except Exception:
        return None
    if not ts.is_bridge_tool(function_name):
        return None
    # Un-collapsed catalog scoped to the session's toolsets, so a restricted
    # session (subagent, kanban worker) can't reach the whole registry via the bridge.
    try:
        current_defs = schemas.get_tool_definitions(enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
                                            quiet_mode=True, skip_tool_search_assembly=True) or []
    except Exception:
        current_defs = []
    args = function_args or {}
    from tools.managed_gateway_identity import CallRef
    call = CallRef(turn_id=ids.turn_id, tool_call_id=ids.tool_call_id, task_id=ids.task_id) if ids else None
    if function_name == ts.TOOL_SEARCH_NAME:
        return ts.dispatch_tool_search(args, current_tool_defs=current_defs, call=call), None
    if function_name == ts.TOOL_DESCRIBE_NAME:
        return ts.dispatch_tool_describe(args, current_tool_defs=current_defs, call=call), None
    # Session-scoped names for the error path below: a core tool stripped from this
    # session (clarify in a subagent) must not be told to "call it directly".
    underlying_name, underlying_args, err = ts.resolve_underlying_call(args, ts.session_tool_names(current_defs))
    if err or not underlying_name:
        if parked := _resolve_parked_bridge_call(ts, args, enabled_toolsets, disabled_toolsets):
            return parked
        return tool_error(err or "tool_call could not be resolved"), None
    if underlying_name == ts.CONNECTOR_BATCH_SENTINEL:
        if not ts.connections_in_scope(current_defs):
            return tool_error("Connectors are not available in this session."), None
        return None, (underlying_name, underlying_args, False)
    # Defense in depth: resolve_underlying_call only checks the global
    # registry; also require membership in the session-scoped catalog.
    # Session-gated GUI tools fail fast with their real reason (#120413):
    # tool_search can never surface them in this session.
    if underlying_name not in ts.scoped_deferrable_names(current_defs):
        if parked := _resolve_parked_bridge_call(ts, args, enabled_toolsets, disabled_toolsets):
            return parked
        return tool_error(ts.scope_block_reason(underlying_name)), None
    # Validate against the deferred tool's concrete schema — the generic
    # ``arguments: object`` bridge schema can't enforce it.
    probe_err = ts.validate_deferred_call_args(underlying_name, underlying_args)
    if probe_err is not None:
        return probe_err, None
    return None, (underlying_name, underlying_args, False)


def _apply_request_middleware(
    function_name: str, function_args: dict[str, Any], ids: CallIds, trace: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """tool_request middleware: returns (args, original_args, trace); fail-open."""
    try:
        from hermes_cli.middleware import apply_tool_request_middleware
        mw = apply_tool_request_middleware(function_name, function_args, **ids.hook_kwargs())
        return mw.payload, mw.original_payload, mw.trace
    except Exception as _mw_err:
        logger.debug("tool_request middleware error: %s", _mw_err)
        return function_args, dict(function_args), trace


def _pre_dispatch_guards(function_name: str, function_args: dict[str, Any], skip_pre_tool_call_hook: bool,
                         ids: CallIds, middleware_trace: list[dict[str, Any]],
                         *, fail_closed: bool = False,
                         ) -> tuple[dict[str, Any], Optional[tuple[Any, str, Optional[str]]]]:
    """Plugin pre_tool_call hook, then ACP edit approval.

    ``(args, None)`` to proceed (args possibly plugin-modified), or
    ``(args, (result, error_type, error_message))`` when blocked.
    """
    # pre_tool_call fires exactly once per execution: one invoke_hook pass yields
    # both the block message and modified args. skip=True: caller already fired it.
    if not skip_pre_tool_call_hook:
        block_message: Optional[str] = None
        try:
            from hermes_cli.plugins import _dispatch_pre_tool_call_hooks
            block_message, modified_args = _dispatch_pre_tool_call_hooks(
                function_name, function_args, middleware_trace=list(middleware_trace), **ids.hook_kwargs(),
            )
            if fail_closed and (
                (block_message is not None and not isinstance(block_message, str)) or
                (modified_args is not None and not isinstance(modified_args, dict))
            ):
                raise ValueError("invalid pre_tool_call policy result")
            if modified_args is not None:
                function_args = modified_args
        except Exception as _hook_err:
            logger.debug("pre_tool_call hook error: %s", _hook_err)
            if fail_closed:
                message = "BLOCKED: pre_tool_call policy evaluation failed"
                return function_args, (tool_error(message), "plugin_policy_error", message)
        if block_message is not None:
            return function_args, (tool_error(block_message), "plugin_block", block_message)

    # ACP/Zed edit approval before any file mutation. The requester is bound
    # via ContextVar only for ACP sessions, so CLI/gateway paths are unaffected.
    try:
        from acp_adapter.edit_approval import maybe_require_edit_approval
        # The same task key the file tool resolves its backend by (``task_id or "default"``).
        edit_block_message = maybe_require_edit_approval(function_name, function_args, ids.task_id or "default")
        if edit_block_message is not None:
            return function_args, (edit_block_message, "edit_approval_denied", None)
    except Exception as _edit_approval_err:
        logger.debug("ACP edit approval guard error: %s", _edit_approval_err)
        if function_name in {"write_file", "patch"}:
            return function_args, (tool_error("Edit approval denied: approval guard failed"), "edit_approval_error", None)
    return function_args, None


@contextmanager
def _approval_observability(ids: CallIds):
    """Bind the approval observability context (turn/tool_call/session ids) for the block."""
    try:
        from approval.context import reset_current_observability_context, set_current_observability_context
        tokens = set_current_observability_context(turn_id=ids.turn_id or "", tool_call_id=ids.tool_call_id or "",
                                                   session_id=ids.session_id or "")
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            reset_current_observability_context(tokens)
        except Exception:
            pass


def dispatch_registry(function_name: str, args: dict, ids: CallIds, kwargs: dict) -> Any:
    record = tool_context.before_tool_handler.get()
    if record is None:
        return registry.dispatch(function_name, args, **kwargs)
    token = tool_context.before_tool_handler.set(None)
    try:
        return registry.dispatch(function_name, args, _before_handler=lambda: record(ids), **kwargs)
    finally:
        tool_context.before_tool_handler.reset(token)


def _execute_tool(function_name: str, function_args: dict[str, Any], original_args: dict[str, Any], ids: CallIds,
                  *, user_task: Optional[str], enabled_tools: Optional[list[str]], skip_tool_execution_middleware: bool,
                  enabled_toolsets: Optional[list[str]] = None, disabled_toolsets: Optional[list[str]] = None,
                  validate_deferred_after_revival: bool = False, tool_policy_checked: bool = False,
                  policy_blocks: Optional[list[str]] = None, approved: Optional[ApprovalSnapshot] = None) -> Any:
    """Run the registry handler (through tool-execution middleware unless skipped)
    with the approval observability context bound for the duration.

    ``approvals.tools`` is enforced innermost, on the args the handler will actually receive (after
    every ``tool_execution`` middleware rewrite), unless *tool_policy_checked* says the agent loop
    already enforced it on those same final args. A block is appended to *policy_blocks*.
    ``approved`` is the connector effect a human approved for this call, frozen right after the
    approval: the call middleware passes on must still be that one."""
    dispatch_kwargs: dict[str, Any] = {
        "task_id": ids.task_id, "session_id": ids.session_id, "conversation_id": ids.conversation_id}
    if function_name == "execute_code":
        dispatch_kwargs["turn_id"] = ids.turn_id
        # Prefer the caller's list so subagents can't overwrite the parent's
        # tool set via the process-global.
        dispatch_kwargs["enabled_tools"] = enabled_tools if enabled_tools is not None else schemas._last_resolved_tool_names
    else:
        dispatch_kwargs["user_task"] = user_task
    from agent.plugin_session_fork import current_turn_origin
    if (turn_origin := current_turn_origin()) is not None:
        # Only inside a plugin session fork ("plugin_fork:<plugin id>"), so a plugin's tool can
        # refuse calls the live agent makes; live-turn handlers see no new kwarg.
        dispatch_kwargs["turn_origin"] = turn_origin

    policy_cleared: list[Any] = []  # deep copy of the args the policy last cleared

    def _policy_refusal(args: dict[str, Any]) -> str | None:
        # Judged on coerced args, and again whenever a later coercion changes them, so an ask digest
        # always names exactly what the handler receives.
        if policy_cleared and policy_cleared[0] == args:
            return None
        if (policy_block := tool_policy_block(function_name, args)) is not None:
            if policy_blocks is not None:
                policy_blocks.append(policy_block)
            return tool_error(policy_block)
        policy_cleared[:] = [copy.deepcopy(args)]
        return None

    def _dispatch(next_args: dict[str, Any]) -> Any:
        if tool_policy_checked:
            policy_cleared[:] = [copy.deepcopy(next_args)]
        if (refusal := _policy_refusal(next_args := coerce_tool_args(function_name, next_args))) is not None:
            return refusal
        from tools.connectors import dispatch_connector_call, is_connector_name
        if is_connector_name(function_name):
            # Execution middleware runs after the approval card was read; compare with the frozen copy,
            # not function_args, which a middleware may have edited in place.
            if approved is not None and (refusal := approved.changed_by(next_args)):
                return tool_error(refusal)
            return dispatch_connector_call(function_name, next_args, ids.tool_call_id, ids.turn_id, ids.task_id,
                                           approved=approved)
        if registry.get_entry(function_name) is None and function_name.startswith("mcp__"):
            from tools.mcp.manager import lookup_parked_mcp_tool, try_revive_parked_tool  # health: allow PLC0415 -- keep MCP runtime lazy on non-MCP calls
            if parked_server := lookup_parked_mcp_tool(function_name):
                if not is_parked_mcp_tool_selected(function_name, parked_server, enabled_toolsets, disabled_toolsets):
                    return tool_error(f"'{function_name}' is not available in this session.")
                if revival_err := try_revive_parked_tool(function_name):
                    return tool_error(revival_err)
                if (enabled_toolsets is not None or disabled_toolsets) and function_name not in _select_tool_names(
                    enabled_toolsets, disabled_toolsets, quiet_mode=True
                ):
                    return tool_error(f"'{function_name}' is not available in this session.")
                if (refusal := _policy_refusal(next_args := coerce_tool_args(function_name, next_args))) is not None:
                    return refusal
        if validate_deferred_after_revival:
            from tools import deferral as ts  # health: allow PLC0415 -- keep deferral lazy on direct calls
            if probe_err := ts.validate_deferred_call_args(function_name, next_args):
                return probe_err
            if (refusal := _policy_refusal(next_args := coerce_tool_args(function_name, next_args))) is not None:
                return refusal
        return device_dispatch(function_name, next_args, dispatch_kwargs, ids.tool_call_id,
                               lambda args, kwargs: dispatch_registry(function_name, args, ids, kwargs))

    with _approval_observability(ids):
        if skip_tool_execution_middleware:
            return _dispatch(function_args)
        from hermes_cli.middleware import run_tool_execution_middleware
        return run_tool_execution_middleware(function_name, function_args, _dispatch, original_args=original_args,
                                             **ids.hook_kwargs())


def _apply_transform_tool_result_hook(function_name: str, function_args: dict[str, Any], result: Any, duration_ms: int,
                                      ids: CallIds) -> Any:
    """transform_tool_result: plugins may replace the final result string.

    Runs after post_tool_call and before the result enters context. Fail-open;
    first string return wins. Gated on has_hook so the no-listener path is cheap.
    """
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if has_hook("transform_tool_result"):
            status, error_type, error_message = _tool_result_observer_fields(function_name, result)
            hook_results = invoke_hook("transform_tool_result", tool_name=function_name, args=function_args,
                                       result=result, **ids.hook_kwargs(), duration_ms=duration_ms,
                                       status=status, error_type=error_type, error_message=error_message)
            return next((r for r in hook_results if isinstance(r, str)), result)
    except Exception as _hook_err:
        logger.debug("transform_tool_result hook error: %s", _hook_err)
    return result


def _elapsed_ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


def handle_plugin_tool_call(
    function_name: str, function_args: dict[str, Any], dispatch: Any, *, task_id: Optional[str] = None,
    session_id: Optional[str] = None, tool_call_id: Optional[str] = None, turn_id: Optional[str] = None,
    api_request_id: Optional[str] = None, conversation_id: Optional[str] = None,
) -> Any:
    """Apply the native policy pipeline to a plugin's scoped registry/MCP dispatch edge.

    Adapted from #138933. The caller retains the native transport and supplies its
    own request identity; these observability fields do not confer authority.
    Unlike the legacy model route, a hook-dispatch exception blocks this call.
    Execution middleware may wrap the call, but may not change authorized arguments.
    """

    ids = CallIds(task_id, session_id, tool_call_id or uuid4().hex, turn_id,
                   api_request_id, conversation_id)
    trace: list[dict[str, Any]] = []
    start = time.monotonic()
    try:
        if refusal := tool_context.hosted_tool_refusal(function_name):
            return tool_error(refusal)
        function_args = coerce_tool_args(function_name, function_args)
        if not isinstance(function_args, dict):
            return tool_error("Plugin tool arguments must be an object")
        function_args, original_args, trace = _apply_request_middleware(function_name, function_args, ids, trace)
        function_args, blocked = _pre_dispatch_guards(
            function_name, function_args, False, ids, trace, fail_closed=True)
        if blocked is not None:
            result, error_type, error_message = blocked
            _emit_post_tool_call_hook(function_name=function_name, function_args=function_args, result=result,
                                      **asdict(ids), status="blocked", error_type=error_type,
                                      error_message=error_message, middleware_trace=trace)
            return result
        # Keep authorization independent of middleware-owned objects. Hooks may
        # have side effects, so do not rerun them before reaching the native sink.
        authorized_args = deepcopy(function_args)

        def _same_authorized_args(value: Any, approved: Any) -> bool:
            if type(value) is not type(approved):
                return False
            if isinstance(approved, dict):
                return value.keys() == approved.keys() and all(
                    _same_authorized_args(value[key], item) for key, item in approved.items())
            if isinstance(approved, (list, tuple)):
                return len(value) == len(approved) and all(
                    _same_authorized_args(item, expected) for item, expected in zip(value, approved))
            return value == approved

        def _dispatch_authorized(next_args: dict[str, Any]) -> Any:
            if not _same_authorized_args(next_args, authorized_args):
                return tool_error("BLOCKED: plugin tool arguments changed after authorization")
            # Dispatch the snapshot, not middleware-owned objects that could be
            # changed after comparison. Do not expose the retained snapshot itself.
            return dispatch(deepcopy(authorized_args))

        with _approval_observability(ids):
            from hermes_cli.middleware import run_tool_execution_middleware
            result = run_tool_execution_middleware(function_name, function_args, _dispatch_authorized,
                                                    original_args=original_args, **ids.hook_kwargs())
        duration_ms = _elapsed_ms(start)
        _emit_post_tool_call_hook(function_name=function_name, function_args=function_args, result=result,
                                  **asdict(ids), duration_ms=duration_ms, middleware_trace=trace)
        return _apply_transform_tool_result_hook(function_name, function_args, result, duration_ms, ids)
    except Exception as exc:
        from storage_user_copy import error_type_name
        error_msg = f"Error executing {function_name}: {exc!s}"
        logger.exception(error_msg)
        result = tool_error(_sanitize_tool_error(error_msg))
        _emit_post_tool_call_hook(function_name=function_name, function_args=function_args, result=result,
                                  **asdict(ids), duration_ms=_elapsed_ms(start), status="error",
                                  error_type=error_type_name(exc), error_message=str(exc))
        return result


def handle_function_call(
    function_name: str, function_args: dict[str, Any], task_id: Optional[str] = None,
    tool_call_id: Optional[str] = None, session_id: Optional[str] = None, turn_id: Optional[str] = None,
    api_request_id: Optional[str] = None, user_task: Optional[str] = None, enabled_tools: Optional[list[str]] = None,
    skip_pre_tool_call_hook: bool = False, skip_tool_request_middleware: bool = False,
    skip_tool_execution_middleware: bool = False, tool_request_middleware_trace: Optional[list[dict[str, Any]]] = None,
    enabled_toolsets: Optional[list[str]] = None, disabled_toolsets: Optional[list[str]] = None,
    conversation_id: Optional[str] = None, tool_policy_checked: bool = False,
) -> str:
    """Route a tool call through hooks/middleware to the registry; returns a JSON string.

    task_id isolates terminal/browser sessions; user_task is forwarded to every handler as a kwarg.
    enabled_tools picks execute_code's sandbox tools (default: the process-global
    ``schemas._last_resolved_tool_names``). skip_pre_tool_call_hook: caller already fired
    it (single-fire contract). enabled/disabled_toolsets scope the Tool Search
    bridge catalog to this session's grant (None = unrestricted). tool_policy_checked: the agent
    loop already enforced ``approvals.tools`` on the final args (never forwarded to a bridged tool).
    """
    received_args = copy.deepcopy(function_args)
    function_args = coerce_tool_args(function_name, function_args)
    # The caller cleared the args it passed; a coercion rewrite here must be judged again.
    tool_policy_checked = tool_policy_checked and function_args == received_args
    if not isinstance(function_args, dict):
        function_args = {}
    trace = list(tool_request_middleware_trace or [])
    function_name = _LEGACY_TOOL_ALIASES.get(function_name, function_name)
    ids = CallIds(task_id, session_id, tool_call_id, turn_id, api_request_id, conversation_id)
    start = time.monotonic()
    if refusal := tool_context.hosted_tool_refusal(function_name):
        # Callers outside the agent loop (execute_code RPC, the session kernel, the MCP bridge,
        # connector batches) meet the same allowlist before bridges, connectors or the registry.
        return tool_error(refusal)

    def _emit(result: Any, **extra: Any) -> Any:
        """Emit post_tool_call with this call's identity fields; returns *result*."""
        _emit_post_tool_call_hook(function_name=function_name, function_args=function_args, result=result,
                                  **asdict(ids), middleware_trace=list(trace), **extra)
        return result

    # Tool Search bridge: tool_search / tool_describe are catalog reads handled
    # inline; tool_call is unwrapped so every downstream hook (pre/post, edit
    # approval, guardrails) sees the real tool name, never the bridge.
    if function_name in {"tool_search", "tool_describe"}:
        _emit_on_tool_start_hook(function_name=function_name, function_args=function_args, ids=ids,
                                 middleware_trace=trace)
    bridged = _dispatch_bridge_tool(function_name, function_args, enabled_toolsets, disabled_toolsets, ids)
    if bridged is not None:
        result, underlying = bridged
        if underlying is None:
            return _emit(result, duration_ms=_elapsed_ms(start))
        from tools.connectors import CONNECTOR_BATCH_SENTINEL, dispatch_connector_batch
        if underlying[0] == CONNECTOR_BATCH_SENTINEL:
            return _emit(dispatch_connector_batch(
                underlying[1]["calls"], ids, user_task=user_task,
                enabled_tools=enabled_tools, middleware_trace=trace,
                enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
            ), duration_ms=_elapsed_ms(start))
        # The caller's skip_* flags describe the WRAPPER call it already policed, never the
        # underlying tool: forwarding them left the real tool with no pre_tool_call hook,
        # no request middleware and no execution middleware at all. Same rule as the
        # connector batch re-dispatch (tools/connectors/dispatch.py).
        underlying_name, underlying_args, needs_validation = underlying
        validate_token = _validate_deferred_after_revival.set(needs_validation)
        try:
            return handle_function_call(
                underlying_name, underlying_args, **asdict(ids), user_task=user_task, enabled_tools=enabled_tools,
                skip_pre_tool_call_hook=False, skip_tool_request_middleware=False,
                skip_tool_execution_middleware=False, tool_request_middleware_trace=list(trace),
                enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
            )
        finally:
            _validate_deferred_after_revival.reset(validate_token)

    from tools.connectors import is_connector_name
    from tools.connectors.gateway.names import parse_connector_name
    if function_name == "manage_connections" or is_connector_name(function_name):
        if "manage_connections" not in _select_tool_names(enabled_toolsets, disabled_toolsets, quiet_mode=True):
            return _emit(tool_error("Connectors are not available in this session."))
        if is_connector_name(function_name) and parse_connector_name(function_name) is None:
            return _emit(tool_error("Malformed connector tool name; expected connectors__<connector>__{tool}."))

    original_args = dict(function_args)
    if not skip_tool_request_middleware:
        function_args, original_args, trace = _apply_request_middleware(function_name, function_args, ids, trace)

    try:
        if function_name in _AGENT_LOOP_TOOLS:
            return tool_error(f"{function_name} must be handled by the agent loop")

        with approvals_checked() as approved_effects:
            function_args, blocked = _pre_dispatch_guards(function_name, function_args, skip_pre_tool_call_hook,
                                                          ids, trace)
        if blocked is not None:
            result, error_type, error_message = blocked
            return _emit(result, status="blocked", error_type=error_type, error_message=error_message)
        # Frozen the moment the approval clears, before any observer below can touch function_args in place.
        # The agent loop's gate ran before this call (hook skipped here) and bound its own.
        approved = ApprovalSnapshot.of(function_name, function_args, approved_effects) or enforced(function_name)
        # Always emit on_tool_start here after _pre_dispatch_guards approves (including ACP edit approval);
        # outer executors skip their own emit for calls routed through handle_function_call.
        _emit_on_tool_start_hook(function_name=function_name, function_args=function_args, ids=ids,
                                 middleware_trace=trace)

        # Any non-read/search tool resets the consecutive-read-loop counter.
        if function_name not in _READ_SEARCH_TOOLS:
            try:
                from tools.builtin.files.tracking import notify_other_tool_call
                notify_other_tool_call(task_id or "default")
            except Exception:
                pass  # file_tools may not be loaded yet

        # duration_ms (monotonic) is exposed to post_tool_call / transform_tool_result.
        start = time.monotonic()
        if function_name == "execute_code" and enabled_tools is not None:
            enabled_tools = _execute_code_tool_names(enabled_tools, enabled_toolsets, disabled_toolsets)
        policy_blocks: list[str] = []
        result = _execute_tool(function_name, function_args, original_args, ids, user_task=user_task,
                               enabled_tools=enabled_tools, skip_tool_execution_middleware=skip_tool_execution_middleware,
                               enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
                               validate_deferred_after_revival=_validate_deferred_after_revival.get(),
                               tool_policy_checked=tool_policy_checked, policy_blocks=policy_blocks,
                               approved=approved)
        duration_ms = _elapsed_ms(start)
        if policy_blocks:
            return _emit(result, duration_ms=duration_ms, status="blocked", error_type="tool_policy_block",
                         error_message=policy_blocks[0])
        _emit(result, duration_ms=duration_ms)
        return _apply_transform_tool_result_hook(function_name, function_args, result, duration_ms, ids)

    except Exception as e:
        from storage_user_copy import error_type_name
        error_msg = f"Error executing {function_name}: {e!s}"
        logger.exception(error_msg)
        return _emit(tool_error(_sanitize_tool_error(error_msg)), duration_ms=_elapsed_ms(start),
                     status="error", error_type=error_type_name(e), error_message=str(e))
