"""Session-tool adapters for a delegated MCP turn.

Identity (session, caller, profile, host) comes from the turn lease. Client
arguments do not replace it. ``caller_kind`` is the closed set operator,
subagent, fork, cron, and oneshot. Cron mutations require operator.
The turn lease is not a prompt field. Errors use a public code and do not
include the lease token, a bearer, or a raw secret.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import contextvars
import json
import logging
import sys
import time
from typing import Any, Callable

from agent.transports.mcp_schema import register_passthrough_tool

logger = logging.getLogger(__name__)

PUBLIC_ERROR_CODES = frozenset({
    "lease_required",
    "lease_rejected",
    "lease_revoked",
    "session_mismatch",
    "invalid_arguments",
    "caller_forbidden",
})

SESSION_TOOL_NAMES = (
    "memory",
    "session_context",
    "session_search",
    "delegate_task",
    "cronjob_manage",
    "todo_list",
    "tool_search",
    "tool_describe",
    "tool_call",
)

SESSION_CONTEXT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["identity", "soul", "memory", "user", "workspace"],
            },
        },
        "max_bytes": {"type": "integer", "minimum": 256, "maximum": 65536},
    },
    "required": [],
}

_CONTEXT_SECTIONS = ("identity", "soul", "memory", "user", "workspace")
_DEFAULT_MAX_BYTES = 16384
_IDENTITY = frozenset({
    "session_id", "sender", "caller_kind", "host_id", "profile", "project", "cwd",
})
_HIDDEN_TASK_FIELDS = frozenset({"acp_command", "acp_args"})
_WILDCARD_SEARCH_QUERIES = frozenset({"*", "list"})
_MAX_DELEGATED_SEARCH_QUERIES = 7
_MAX_DELEGATED_DESCRIBE_NAMES = 10
_MAX_DELEGATED_TOOL_CALLS = 10

_TOOL_SEARCH_DESCRIPTION = (
    "Search connected Hermes MCP server (mcp__*) and hosted connector (connectors__*) "
    "tools by keyword. Pass one query per capability (e.g. ['linear list issues']), "
    "or ['*'] / ['list'] to list available MCP servers. Returns matching tool names, "
    "descriptions, and available_sources. Call tool_describe for full schemas, then "
    "tool_call to invoke."
)
_TOOL_SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "Keyword queries per capability, or ['*'] / ['list'] to list available servers.",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 50,
            "description": "Max matches per query (default 5).",
        },
    },
    "required": ["queries"],
}

_TOOL_DESCRIBE_DESCRIPTION = (
    "Load full JSON parameter schemas for MCP (mcp__*) or hosted connector "
    "(connectors__*) tools returned by tool_search. Batch multiple names in one call."
)
_TOOL_DESCRIBE_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "names": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "Exact MCP or connector tool names returned by tool_search.",
        },
    },
    "required": ["names"],
}

_TOOL_CALL_DESCRIPTION = (
    "Invoke one or more connected Hermes MCP (mcp__*) or hosted connector "
    "(connectors__*) tools via calls=[{name, arguments}, ...]. Arguments must match "
    "tool_describe schemas. Core shell, file, browser, and desktop tools are not "
    "available through this bridge."
)
_TOOL_CALL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact MCP (mcp__*) or connector (connectors__*) tool name.",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "Arguments matching the tool schema.",
                    },
                },
                "required": ["name", "arguments"],
            },
            "minItems": 1,
            "description": "One or more MCP or connector tool invocations.",
        },
    },
    "required": ["calls"],
}

_ALLOWLISTS: dict[str, frozenset[str]] = {
    "memory": frozenset({
        "target", "operations", "action", "content", "old_text", "new_text",
    }),
    "session_context": frozenset({"sections", "max_bytes"}),
    "session_search": frozenset({
        "query", "limit", "sort", "detail", "after", "before", "exclude_session_ids",
        "session_id", "around_message_id", "window", "role_filter",
    }),
    "delegate_task": frozenset({
        "tasks", "action", "subagent_id", "message", "goal", "context", "images",
        "max_iterations", "output_schema", "role",
    }),
    "cronjob_manage": frozenset({
        "action", "job_id", "prompt", "schedule", "name", "repeat", "deliver",
        "failure_deliver", "skills", "paused", "paused_reason", "pinned", "catch_up",
        "wrap_response", "script", "monitor", "no_agent", "context_from", "continuity",
        "enabled_toolsets", "workdir", "timezone", "attach_to_session",
    }),
    "todo_list": frozenset({"todos", "merge"}),
    "tool_search": frozenset({"queries", "limit"}),
    "tool_describe": frozenset({"names"}),
    "tool_call": frozenset({"calls"}),
}

_LEASE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "delegated_mcp_active_lease", default=None,
)
_COMMIT_FENCE: contextvars.ContextVar[Callable[[], Any] | None] = contextvars.ContextVar(
    "delegated_mcp_commit_fence", default=None,
)


def tool_error(tool: str, code: str, *, key: str | None = None) -> str:
    body: dict[str, Any] = {"error": code, "tool": tool}
    if key is not None:
        body["key"] = key
    return json.dumps(body, ensure_ascii=False)


def _run(lease: Any, fn: Callable[[], Any]) -> Any:
    return lease.context.copy().run(fn)


def _kept_identity(name: str, args: dict[str, Any]) -> set[str]:
    keep: set[str] = set()
    if name == "session_search" and args.get("around_message_id") is not None:
        keep.add("session_id")
    return keep


_HARNESS_METADATA = frozenset({"toolSummary"})
_CANCEL_ATTR = "_delegated_mcp_cancel"
_GRANT_GATED_TOOLS = frozenset({
    "memory",
    "session_search",
    "delegate_task",
    "cronjob_manage",
    "todo_list",
})


class _CallCancelledError(Exception):
    """Internal abort raised when cooperative cancellation or lease revocation triggers."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _check_call_authority(lease: Any, agent: Any, *, check_lease: bool = True) -> None:
    """Fail closed if cooperative cancellation fired or the turn lease is no longer valid."""
    from tools.context import is_interrupted

    if is_interrupted():
        raise _CallCancelledError("tool_timeout")
    for owner in (lease, agent):
        cancel = getattr(owner, _CANCEL_ATTR, None)
        if cancel is not None and cancel.is_set():
            raise _CallCancelledError("tool_timeout")
    if not check_lease:
        return
    from agent.delegated_mcp_scope import (
        DelegatedMcpLease,
        DelegatedMcpLeaseError,
        validate_lease,
    )

    if isinstance(lease, DelegatedMcpLease):
        try:
            validate_lease(
                lease.token,
                expected_host_id=lease.host_id,
                expected_home_key=lease.home_key,
            )
        except DelegatedMcpLeaseError as exc:
            raise _CallCancelledError("lease_revoked") from exc


def _tool_grant_block(agent: Any, tool_name: str) -> str | None:
    """Enforce the parent agent's tool grant (valid_tool_names / toolsets) for native tools."""
    if tool_name not in _GRANT_GATED_TOOLS:
        return None
    if hasattr(agent, "valid_tool_names"):
        valid = getattr(agent, "valid_tool_names", None)
        if isinstance(valid, (set, frozenset, list, tuple)) and tool_name not in valid:
            return f"Tool '{tool_name}' is not enabled for this session."
    enabled, disabled = _agent_toolsets(agent)
    if enabled is not None or disabled is not None:
        from tools.toolsets import _select_tool_names

        allowed = _select_tool_names(enabled, disabled, quiet_mode=True)
        if tool_name not in allowed:
            return f"Tool '{tool_name}' is not enabled for this session."
    return None


def _strip_spoofed_identity(name: str, args: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(args)
    keep = _kept_identity(name, cleaned)
    for key in list(cleaned):
        if key in _IDENTITY and key not in keep:
            cleaned.pop(key, None)
    return cleaned


def _apply_request_middleware_lazy(
    tool_name: str,
    function_args: dict[str, Any],
    ids: Any,
    trace: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run tool_request middleware without importing ``tools.calls`` (avoids pulling ``gateway``)."""
    try:
        from hermes_cli.middleware import apply_tool_request_middleware

        mw = apply_tool_request_middleware(tool_name, function_args, **ids.hook_kwargs())
        return mw.payload, mw.original_payload, mw.trace
    except Exception as exc:
        logger.debug("delegated_mcp tool_request middleware error: %s", exc, exc_info=True)
        return function_args, dict(function_args), trace


def _result_observer_fields(result: Any) -> tuple[str, str | None, str | None]:
    """Derive ``(status, error_type, error_message)`` from a JSON tool result."""
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except ValueError:
            return "ok", None, None
        if isinstance(parsed, dict) and parsed.get("error"):
            err = str(parsed["error"])
            return "error", "tool_error", err
    return "ok", None, None


def _emit_post_tool_call_lazy(
    *,
    function_name: str,
    function_args: dict[str, Any],
    result: Any,
    ids: Any,
    duration_ms: int = 0,
    status: str | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    middleware_trace: list[dict[str, Any]] | None = None,
) -> None:
    """Emit ``post_tool_call`` via ``hermes_cli.lifecycle`` without importing ``tools.calls``."""
    calls_mod = sys.modules.get("tools.calls")
    suppressed = getattr(calls_mod, "_post_tool_call_hook_suppressed", None) if calls_mod is not None else None
    if suppressed is not None and suppressed.get():
        return
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook

        if not has_hook("post_tool_call"):
            return
        if status is None:
            status, error_type, error_message = _result_observer_fields(result)
        invoke_hook(
            "post_tool_call",
            tool_name=function_name,
            args=function_args,
            result=result,
            **ids.hook_kwargs(),
            duration_ms=duration_ms,
            status=status,
            error_type=error_type,
            error_message=error_message,
            middleware_trace=list(middleware_trace or []),
        )
    except Exception as exc:
        logger.debug("delegated_mcp post_tool_call hook error: %s", exc, exc_info=True)


def _apply_transform_result_lazy(
    function_name: str,
    function_args: dict[str, Any],
    result: Any,
    duration_ms: int,
    ids: Any,
) -> Any:
    """Emit ``transform_tool_result`` via ``hermes_cli.lifecycle`` without importing ``tools.calls``."""
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook

        if has_hook("transform_tool_result"):
            status, error_type, error_message = _result_observer_fields(result)
            hook_results = invoke_hook(
                "transform_tool_result",
                tool_name=function_name,
                args=function_args,
                result=result,
                **ids.hook_kwargs(),
                duration_ms=duration_ms,
                status=status,
                error_type=error_type,
                error_message=error_message,
            )
            return next((r for r in hook_results if isinstance(r, str)), result)
    except Exception as exc:
        logger.debug("delegated_mcp transform_tool_result hook error: %s", exc, exc_info=True)
    return result


def _authorize_and_execute(
    lease: Any,
    tool_name: str,
    args: dict[str, Any],
    execute: Callable[[Any, dict[str, Any]], str],
) -> str:
    """Route a delegated session tool through Hermes's authorization and middleware envelope.

    Enforces hosted-tool refusal, the parent agent's tool grant, request and
    execution middleware, plugin ``pre_tool_call`` veto, agent guardrails, and
    pre-execution cooperative cancellation / lease revalidation before invoking
    *execute* with lease-bound identity intact.
    """
    agent = lease.agent_ref()
    if agent is None:
        return tool_error(tool_name, "lease_rejected")

    def _body() -> str:
        from tools.context import CallIds, hosted_tool_refusal

        try:
            _check_call_authority(lease, agent)
        except _CallCancelledError as exc:
            return tool_error(tool_name, exc.code)

        refusal = hosted_tool_refusal(tool_name)
        if refusal is not None:
            return json.dumps({"error": refusal, "tool": tool_name}, ensure_ascii=False)

        scope_block = _tool_grant_block(agent, tool_name)
        turn_id = getattr(lease, "turn_id", None) or ""
        call_id = f"{turn_id}:{tool_name}" if turn_id else None
        ids = CallIds(
            task_id=lease.session_id,
            session_id=lease.session_id,
            tool_call_id=call_id,
            turn_id=turn_id or None,
        )
        start = time.monotonic()
        trace: list[dict[str, Any]] = []
        request_args, original_args, trace = _apply_request_middleware_lazy(
            tool_name, dict(args), ids, trace,
        )
        if not isinstance(request_args, dict):
            request_args = dict(args)
        request_args = _strip_spoofed_identity(tool_name, request_args)

        def _emit(result: Any, *, fn_args: dict[str, Any] | None = None, **extra: Any) -> Any:
            _emit_post_tool_call_lazy(
                function_name=tool_name,
                function_args=fn_args if fn_args is not None else request_args,
                result=result,
                ids=ids,
                middleware_trace=list(trace),
                **extra,
            )
            return result

        def _authorized_dispatch(next_args: Any) -> str:
            final_args = (
                _strip_spoofed_identity(tool_name, next_args)
                if isinstance(next_args, dict)
                else dict(request_args)
            )
            if scope_block is not None:
                blocked = json.dumps({"error": scope_block, "tool": tool_name}, ensure_ascii=False)
                return _emit(
                    blocked,
                    fn_args=final_args,
                    status="blocked",
                    error_type="tool_scope_block",
                    error_message=scope_block,
                )

            block_message: str | None = None
            try:
                from hermes_cli.plugins import _dispatch_pre_tool_call_hooks

                block_message, modified_args = _dispatch_pre_tool_call_hooks(
                    tool_name,
                    final_args,
                    middleware_trace=list(trace),
                    **ids.hook_kwargs(),
                )
                if isinstance(modified_args, dict):
                    final_args = _strip_spoofed_identity(tool_name, modified_args)
            except Exception as exc:
                logger.debug("delegated_mcp pre_tool_call hook error: %s", exc, exc_info=True)
            if block_message is not None:
                blocked = json.dumps({"error": block_message, "tool": tool_name}, ensure_ascii=False)
                return _emit(
                    blocked,
                    fn_args=final_args,
                    status="blocked",
                    error_type="plugin_block",
                    error_message=block_message,
                )

            guardrails = getattr(agent, "_tool_guardrails", None)
            if guardrails is not None and callable(getattr(guardrails, "before_call", None)):
                decision = guardrails.before_call(tool_name, final_args)
                if not getattr(decision, "allows_execution", True):
                    msg = getattr(decision, "message", None) or "Tool blocked by guardrail policy"
                    blocked = json.dumps({"error": msg, "tool": tool_name}, ensure_ascii=False)
                    return _emit(
                        blocked,
                        fn_args=final_args,
                        status="blocked",
                        error_type="guardrail_block",
                        error_message=msg,
                    )

            try:
                _check_call_authority(lease, agent)
            except _CallCancelledError as exc:
                return tool_error(tool_name, exc.code)

            try:
                result = execute(agent, final_args)
            except _CallCancelledError as exc:
                return tool_error(tool_name, exc.code)

            duration_ms = int((time.monotonic() - start) * 1000)
            _emit(result, fn_args=final_args, duration_ms=duration_ms)
            return _apply_transform_result_lazy(
                tool_name, final_args, result, duration_ms, ids,
            )

        from hermes_cli.middleware import run_tool_execution_middleware

        return run_tool_execution_middleware(
            tool_name,
            request_args,
            _authorized_dispatch,
            original_args=original_args,
            **ids.hook_kwargs(),
        )

    return _run(lease, _body)


def _strip_harness_metadata(
    args: dict[str, Any], *, allowed: frozenset[str] = frozenset()
) -> None:
    for key in _HARNESS_METADATA:
        if key in allowed:
            continue
        if key in args and (isinstance(args[key], str) or args[key] is None):
            args.pop(key, None)


def _prepare(name: str, arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(arguments, dict):
        return None, tool_error(name, "invalid_arguments")
    args = dict(arguments)
    keep = _kept_identity(name, args)
    for key in list(args):
        if key in _IDENTITY and key not in keep:
            args.pop(key, None)
    allowed = _ALLOWLISTS[name]
    _strip_harness_metadata(args, allowed=allowed)
    for key in args:
        if key not in allowed:
            return None, tool_error(name, "invalid_arguments", key=key)
    return args, None


def _stage_memory(subsystem: str, payload: dict[str, Any], *, summary: str, origin: str) -> dict[str, Any]:
    from approval.write_approval import stage_write

    return stage_write(subsystem, payload, summary=summary, origin=origin, commit_fence=_COMMIT_FENCE.get())


def _make_memory_commit_fence(lease: Any, agent: Any) -> Callable[[], Any]:
    @contextlib.contextmanager
    def _fence():
        from agent.delegated_mcp_scope import DelegatedMcpLease, DelegatedMcpLeaseError, commit_fence
        from approval.write_approval import StagedWriteAbortedError

        def _check_cancel() -> None:
            try:
                _check_call_authority(lease, agent, check_lease=False)
            except _CallCancelledError as exc:
                raise StagedWriteAbortedError(exc.code) from exc

        if isinstance(lease, DelegatedMcpLease):
            try:
                with commit_fence(lease, check_cancelled=_check_cancel):
                    yield
            except DelegatedMcpLeaseError as exc:
                raise StagedWriteAbortedError("lease_revoked") from exc
        else:
            _check_cancel()
            yield

    return _fence


def _memory(lease: Any, args: dict[str, Any]) -> str:
    from approval.write_approval import MEMORY, StagedWriteAbortedError

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        payload = {
            key: final_args[key]
            for key in ("target", "operations", "action", "content", "old_text", "new_text")
            if key in final_args
        }
        fence_tok = _COMMIT_FENCE.set(_make_memory_commit_fence(lease, agent))
        try:
            receipt = _stage_memory(MEMORY, payload, summary="memory write", origin="foreground")
        except StagedWriteAbortedError as exc:
            raise _CallCancelledError(exc.code) from exc
        finally:
            _COMMIT_FENCE.reset(fence_tok)
        return json.dumps(receipt, ensure_ascii=False)

    return _authorize_and_execute(lease, "memory", args, _exec)


def _load_soul_text() -> str:
    from agent.prompt_builder import load_soul_md

    text = load_soul_md()
    return "" if not text else str(text)


def _load_profile_note(target: str) -> str:
    """Sanitized prompt block from the profile MemoryStore, inside the lease context."""
    from tools.memory_tool import load_on_disk_store

    text = load_on_disk_store().format_for_system_prompt(target)
    return "" if not text else str(text)


def _load_memory_text() -> str:
    return _load_profile_note("memory")


def _load_user_text() -> str:
    return _load_profile_note("user")


def _redact_text(text: str) -> str:
    from agent.redact import redact_sensitive_text

    return redact_sensitive_text(str(text))


def _text_section(loader: Callable[[], str]) -> dict[str, Any]:
    try:
        text = loader()
    except Exception as exc:  # health: allow BLE001 -- fail-closed context loader logs only exception type to avoid leaking user or memory text
        logger.debug("delegated_mcp context section failed type=%s", type(exc).__name__)
        return {"unavailable": True}
    if text is None:
        text = ""
    return {"text": _redact_text(str(text))}


def _fit_context(payload: dict[str, Any], max_bytes: int) -> str:
    def _dump() -> str:
        return json.dumps(payload, ensure_ascii=False)

    def _nbytes() -> int:
        return len(_dump().encode("utf-8"))

    payload["truncated"] = False
    if _nbytes() <= max_bytes:
        return _dump()
    payload["truncated"] = True

    def _shrink_one() -> bool:
        for body in payload["sections"].values():
            if not isinstance(body, dict):
                continue
            for key, value in list(body.items()):
                if isinstance(value, str) and value:
                    cut = max(1, len(value) // 2)
                    body[key] = value[:-cut]
                    return True
        return False

    while _nbytes() > max_bytes and _shrink_one():
        pass

    def _drop_one_string() -> bool:
        for body in payload["sections"].values():
            if not isinstance(body, dict):
                continue
            for key, value in list(body.items()):
                if isinstance(value, str):
                    body.pop(key, None)
                    return True
        return False

    while _nbytes() > max_bytes and _drop_one_string():
        pass
    while _nbytes() > max_bytes and payload["sections"]:
        payload["sections"].pop(next(reversed(payload["sections"])))
    raw = _dump()
    if len(raw.encode("utf-8")) > max_bytes:
        payload.clear()
        payload["sections"] = {}
        payload["truncated"] = True
        raw = _dump()
    return raw


def _parse_session_context_args(
    args: dict[str, Any],
) -> tuple[list[str] | None, int | None, str | None]:
    """Parse and validate ``session_context`` arguments; returns ``(sections, max_bytes, err_key)``."""
    if "max_bytes" in args and args["max_bytes"] is not None:
        max_bytes = args["max_bytes"]
        if type(max_bytes) is not int or not 256 <= max_bytes <= 65536:
            return None, None, "max_bytes"
    else:
        max_bytes = _DEFAULT_MAX_BYTES
    if "sections" in args and args["sections"] is not None:
        names = args["sections"]
        if (
            not isinstance(names, list)
            or any(not isinstance(name, str) or name not in _CONTEXT_SECTIONS for name in names)
        ):
            return None, None, "sections"
    else:
        names = list(_CONTEXT_SECTIONS)
    return names, max_bytes, None


def _session_context(lease: Any, args: dict[str, Any]) -> str:
    _, _, err_key = _parse_session_context_args(args)
    if err_key is not None:
        return tool_error("session_context", "invalid_arguments", key=err_key)

    section_builders: dict[str, Callable[[], dict[str, Any]]] = {
        "identity": lambda: {
            "session_id": lease.session_id,
            "caller_kind": lease.caller_kind,
            "host_id": lease.host_id,
            "project": lease.project,
            "cwd": lease.cwd,
            "turn_id": lease.turn_id,
        },
        "workspace": lambda: {"project": lease.project, "cwd": lease.cwd},
        "soul": lambda: _text_section(_load_soul_text),
        "memory": lambda: _text_section(_load_memory_text),
        "user": lambda: _text_section(_load_user_text),
    }

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        names, max_bytes, final_err = _parse_session_context_args(final_args)
        if final_err is not None or names is None or max_bytes is None:
            return tool_error("session_context", "invalid_arguments", key=final_err)
        sections = {name: section_builders[name]() for name in names}
        return _fit_context({"sections": sections, "truncated": False}, max_bytes)

    return _authorize_and_execute(lease, "session_context", args, _exec)


def _session_search(**kwargs: Any) -> str:
    from tools.session_search_tool import session_search

    return session_search(**kwargs)


def _search(lease: Any, args: dict[str, Any]) -> str:
    session_id = args.get("session_id") if "session_id" in args else None
    # session_search treats "profile/id" as another profile when profile is empty.
    if isinstance(session_id, str) and "/" in session_id:
        return tool_error("session_search", "invalid_arguments", key="session_id")

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        final_sid = final_args.get("session_id") if "session_id" in final_args else None
        if isinstance(final_sid, str) and "/" in final_sid:
            return tool_error("session_search", "invalid_arguments", key="session_id")
        return _session_search(
            query=final_args.get("query", ""),
            role_filter=final_args.get("role_filter"),
            limit=final_args.get("limit"),
            current_session_id=lease.session_id,
            session_id=final_sid,
            around_message_id=final_args.get("around_message_id"),
            window=final_args.get("window", 5),
            sort=final_args.get("sort"),
            profile=None,
            detail=final_args.get("detail", "adaptive"),
            after=final_args.get("after"),
            before=final_args.get("before"),
            exclude_session_ids=final_args.get("exclude_session_ids"),
        )

    return _authorize_and_execute(lease, "session_search", args, _exec)


def _delegate(lease: Any, args: dict[str, Any]) -> str:
    def _clean_tasks(payload: dict[str, Any]) -> dict[str, Any]:
        tasks = payload.get("tasks")
        if not isinstance(tasks, list):
            return payload
        cleaned = dict(payload)
        cleaned["tasks"] = [
            {key: value for key, value in task.items() if key not in _HIDDEN_TASK_FIELDS}
            if isinstance(task, dict) else task
            for task in tasks
        ]
        return cleaned

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        return agent._dispatch_delegate_task(_clean_tasks(final_args))

    return _authorize_and_execute(lease, "delegate_task", _clean_tasks(args), _exec)


def _operator_gate(lease: Any, tool_name: str) -> str | None:
    if lease.caller_kind != "operator":
        return tool_error(tool_name, "caller_forbidden")
    return None


def _cronjob_handler(args: dict[str, Any], session_id: str | None = None, **kwargs: Any) -> str:
    from tools.cronjob_tools import _cronjob_handler as handler

    return handler(args, session_id=session_id)


def _cron(lease: Any, args: dict[str, Any]) -> str:
    refused = _operator_gate(lease, "cronjob_manage")
    if refused:
        return refused

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        allowed = _ALLOWLISTS["cronjob_manage"]
        filtered = {key: value for key, value in final_args.items() if key in allowed}
        return _cronjob_handler(filtered, session_id=lease.session_id)

    return _authorize_and_execute(lease, "cronjob_manage", args, _exec)


def _todo_tool(todos: Any = None, merge: bool = False, store: Any = None) -> str:
    from tools.todo_tool import todo_tool

    return todo_tool(todos=todos, merge=merge, store=store)


def _todo(lease: Any, args: dict[str, Any]) -> str:
    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        store = getattr(agent, "_todo_store", None)
        todos = final_args.get("todos") if "todos" in final_args else None
        merge = bool(final_args.get("merge") or False)
        return _todo_tool(todos=todos, merge=merge, store=store)

    return _authorize_and_execute(lease, "todo_list", args, _exec)


def _agent_toolsets(agent: Any) -> tuple[list[str] | None, list[str] | None]:
    enabled = getattr(agent, "enabled_toolsets", None)
    disabled = getattr(agent, "disabled_toolsets", None)
    return enabled, disabled


def _is_delegated_bridge_tool(name: Any) -> bool:
    if not isinstance(name, str) or not name:
        return False
    if name.startswith("mcp__"):
        return True
    from tools.connectors import CONNECTOR_BATCH_SENTINEL, is_connector_name

    return is_connector_name(name) and name != CONNECTOR_BATCH_SENTINEL


def _get_session_tool_defs(
    enabled_toolsets: list[str] | None,
    disabled_toolsets: list[str] | None,
) -> list[dict[str, Any]]:
    from tools.schemas import get_tool_definitions

    return (
        get_tool_definitions(
            enabled_toolsets=enabled_toolsets,
            disabled_toolsets=disabled_toolsets,
            quiet_mode=True,
            skip_tool_search_assembly=True,
        )
        or []
    )


def _handle_function_call(function_name: str, function_args: dict[str, Any], **kwargs: Any) -> str:
    from tools.calls import handle_function_call

    return handle_function_call(function_name, function_args, **kwargs)


def _scope_bridge_defs(
    raw_defs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Filter session tool definitions down to MCP and hosted connector scope.

    ``dispatch_defs`` keeps ``manage_connections`` solely as the scope signal
    read by ``tools.connectors.search.connections_in_scope``; callers strip it
    from any output so non-MCP/non-connector tools are never exposed.
    """
    from tools.tool_search_catalog import _fn

    mcp_only: list[dict[str, Any]] = []
    manage_def: dict[str, Any] | None = None
    for td in raw_defs:
        if not isinstance(td, dict):
            continue
        name = _fn(td).get("name", "")
        if _is_delegated_bridge_tool(name):
            mcp_only.append(td)
        elif name == "manage_connections" and manage_def is None:
            manage_def = td
    has_connectors = manage_def is not None
    dispatch_defs = mcp_only + ([manage_def] if manage_def is not None else [])
    return mcp_only, dispatch_defs, has_connectors


def _available_sources_from_catalog(catalog: list[Any]) -> list[dict[str, Any]]:
    from tools.tool_search_catalog import _listing_group_label

    counts: Counter[str] = Counter()
    for entry in catalog:
        source_name = getattr(entry, "source_name", "") or ""
        if source_name:
            label = _listing_group_label(source_name)
        else:
            name = getattr(entry, "name", "") or ""
            parts = name.split("__", 2)
            label = parts[1] if name.startswith("mcp__") and len(parts) == 3 and parts[1] else "other"
        counts[label] += 1
    return [{"name": name, "tool_count": counts[name]} for name in sorted(counts)]


def _normalize_string_list(raw: Any, *, max_items: int, dedupe: bool) -> list[str] | None:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            return None
        text = item.strip()
        if text and (not dedupe or text not in out):
            out.append(text)
    if not out or len(out) > max_items:
        return None
    return out


def _parse_json_maybe(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _bridge_call_ref(lease: Any) -> Any:
    from tools.managed_gateway_identity import CallRef

    turn_id = getattr(lease, "turn_id", None)
    return CallRef(turn_id=turn_id, tool_call_id=None) if turn_id else None


def _parse_tool_search_args(
    args: dict[str, Any],
) -> tuple[list[str] | None, int | None, str | None]:
    queries = _normalize_string_list(
        args.get("queries"), max_items=_MAX_DELEGATED_SEARCH_QUERIES, dedupe=False,
    )
    if queries is None:
        return None, None, "queries"
    raw_limit = args.get("limit")
    if raw_limit is not None and (
        isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1 or raw_limit > 50
    ):
        return None, None, "limit"
    return queries, raw_limit, None


def _tool_search(lease: Any, args: dict[str, Any]) -> str:
    agent = lease.agent_ref()
    if agent is None:
        return tool_error("tool_search", "lease_rejected")
    _, _, err_key = _parse_tool_search_args(args)
    if err_key is not None:
        return tool_error("tool_search", "invalid_arguments", key=err_key)

    enabled_toolsets, disabled_toolsets = _agent_toolsets(agent)

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        queries, raw_limit, final_err = _parse_tool_search_args(final_args)
        if final_err is not None or queries is None:
            return tool_error("tool_search", "invalid_arguments", key=final_err)
        from tools.connectors import is_connector_name
        from tools.deferral import _deferrable_in, build_catalog, dispatch_tool_search

        raw_defs = _get_session_tool_defs(enabled_toolsets, disabled_toolsets)
        mcp_only_defs, dispatch_defs, _has_connectors = _scope_bridge_defs(raw_defs)
        catalog = build_catalog(_deferrable_in(mcp_only_defs))
        available_sources = _available_sources_from_catalog(catalog)

        wildcard_positions = {
            idx for idx, query in enumerate(queries) if query.lower() in _WILDCARD_SEARCH_QUERIES
        }
        real_queries = [query for idx, query in enumerate(queries) if idx not in wildcard_positions]

        if not real_queries:
            payload: dict[str, Any] = {
                "queries": queries,
                "total_available": len(catalog),
                "available_sources": available_sources,
                "results": [
                    {"query": query, "matches": [], "available_sources": available_sources}
                    for query in queries
                ],
                "tools": {},
            }
            return json.dumps(payload, ensure_ascii=False)

        search_args: dict[str, Any] = {"queries": real_queries}
        if raw_limit is not None:
            search_args["limit"] = raw_limit
        raw_result = dispatch_tool_search(
            search_args,
            current_tool_defs=dispatch_defs,
            call=_bridge_call_ref(lease),
        )
        parsed = _parse_json_maybe(raw_result)
        if not isinstance(parsed, dict) or "results" not in parsed:
            return raw_result if isinstance(raw_result, str) else json.dumps(parsed, ensure_ascii=False)

        raw_tools_val = parsed.get("tools")
        raw_tools: dict[str, Any] = raw_tools_val if isinstance(raw_tools_val, dict) else {}
        tools_map = {
            name: record for name, record in raw_tools.items() if _is_delegated_bridge_tool(name)
        }
        real_results_val = parsed.get("results")
        real_results: list[Any] = real_results_val if isinstance(real_results_val, list) else []
        real_iter = iter(real_results)
        merged_results: list[dict[str, Any]] = []
        for idx, query in enumerate(queries):
            if idx in wildcard_positions:
                merged_results.append({
                    "query": query,
                    "matches": [],
                    "available_sources": available_sources,
                })
                continue
            group = next(real_iter, None)
            if not isinstance(group, dict):
                group = {"query": query, "matches": []}
            matches = [
                match for match in (group.get("matches") or []) if _is_delegated_bridge_tool(match)
            ]
            cleaned = dict(group)
            cleaned["matches"] = matches
            if "available_sources" in cleaned or (not matches and available_sources):
                cleaned["available_sources"] = available_sources
            merged_results.append(cleaned)

        remote_count = sum(1 for name in tools_map if is_connector_name(name))
        parsed["queries"] = queries
        parsed["total_available"] = len(catalog) + remote_count
        parsed["available_sources"] = available_sources
        parsed["results"] = merged_results
        parsed["tools"] = tools_map
        return json.dumps(parsed, ensure_ascii=False)

    return _authorize_and_execute(lease, "tool_search", args, _exec)


def _tool_describe(lease: Any, args: dict[str, Any]) -> str:
    agent = lease.agent_ref()
    if agent is None:
        return tool_error("tool_describe", "lease_rejected")
    if (
        _normalize_string_list(
            args.get("names"), max_items=_MAX_DELEGATED_DESCRIBE_NAMES, dedupe=True,
        )
        is None
    ):
        return tool_error("tool_describe", "invalid_arguments", key="names")

    enabled_toolsets, disabled_toolsets = _agent_toolsets(agent)

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        names = _normalize_string_list(
            final_args.get("names"), max_items=_MAX_DELEGATED_DESCRIBE_NAMES, dedupe=True,
        )
        if names is None:
            return tool_error("tool_describe", "invalid_arguments", key="names")
        from tools.deferral import dispatch_tool_describe

        allowed = [name for name in names if _is_delegated_bridge_tool(name)]
        refused = [name for name in names if not _is_delegated_bridge_tool(name)]
        refused_errors = {
            name: f"'{name}' is not an MCP or hosted connector tool and cannot be described through this bridge."
            for name in refused
        }
        if not allowed:
            return json.dumps({"tools": {}, "errors": refused_errors}, ensure_ascii=False)

        raw_defs = _get_session_tool_defs(enabled_toolsets, disabled_toolsets)
        _mcp_only_defs, dispatch_defs, _has_connectors = _scope_bridge_defs(raw_defs)
        raw_result = dispatch_tool_describe(
            {"names": allowed},
            current_tool_defs=dispatch_defs,
            call=_bridge_call_ref(lease),
        )
        parsed = _parse_json_maybe(raw_result)
        if not isinstance(parsed, dict):
            return raw_result if isinstance(raw_result, str) else json.dumps(parsed, ensure_ascii=False)
        raw_tools_val = parsed.get("tools")
        raw_tools: dict[str, Any] = raw_tools_val if isinstance(raw_tools_val, dict) else {}
        parsed["tools"] = {
            name: spec for name, spec in raw_tools.items() if _is_delegated_bridge_tool(name)
        }
        if refused_errors:
            raw_errors_val = parsed.get("errors")
            errors: dict[str, Any] = dict(raw_errors_val) if isinstance(raw_errors_val, dict) else {}
            errors.update(refused_errors)
            parsed["errors"] = errors
        return json.dumps(parsed, ensure_ascii=False)

    return _authorize_and_execute(lease, "tool_describe", args, _exec)


def _parse_tool_call_entries(args: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any]]] | None, str | None]:
    raw_calls = args.get("calls")
    if not isinstance(raw_calls, list) or not raw_calls or len(raw_calls) > _MAX_DELEGATED_TOOL_CALLS:
        return None, "calls"
    entries: list[tuple[str, dict[str, Any]]] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            return None, f"calls[{idx}]"
        extra = sorted(set(item) - {"name", "arguments"})
        if extra:
            return None, f"calls[{idx}].{extra[0]}"
        raw_name = item.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None, f"calls[{idx}].name"
        name = raw_name.strip()
        raw_args = item.get("arguments")
        if raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
            call_args: dict[str, Any] = {}
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except ValueError:
                return None, f"calls[{idx}].arguments"
            if not isinstance(parsed_args, dict):
                return None, f"calls[{idx}].arguments"
            call_args = parsed_args
        elif isinstance(raw_args, dict):
            call_args = dict(raw_args)
        else:
            return None, f"calls[{idx}].arguments"
        entries.append((name, call_args))
    return entries, None


def _tool_call(lease: Any, args: dict[str, Any]) -> str:
    agent = lease.agent_ref()
    if agent is None:
        return tool_error("tool_call", "lease_rejected")
    entries, err_key = _parse_tool_call_entries(args)
    if err_key is not None or entries is None:
        return tool_error("tool_call", "invalid_arguments", key=err_key)

    enabled_toolsets, disabled_toolsets = _agent_toolsets(agent)

    def _exec(agent: Any, final_args: dict[str, Any]) -> str:
        _check_call_authority(lease, agent)
        final_entries, final_err = _parse_tool_call_entries(final_args)
        if final_err is not None or final_entries is None:
            return tool_error("tool_call", "invalid_arguments", key=final_err)
        from agent.redact import redact_sensitive_text
        from tools.connectors import is_connector_name
        from tools.connectors.gateway.names import parse_connector_name
        from tools.context import is_interrupted
        from tools.deferral import scoped_deferrable_names, validate_deferred_call_args

        raw_defs = _get_session_tool_defs(enabled_toolsets, disabled_toolsets)
        mcp_only_defs, _dispatch_defs, has_connectors = _scope_bridge_defs(raw_defs)
        scoped_mcp_names = frozenset(
            name for name in scoped_deferrable_names(mcp_only_defs) if name.startswith("mcp__")
        )

        results: list[dict[str, Any]] = []
        for idx, (name, call_args) in enumerate(final_entries):
            if is_interrupted():
                for rem_idx, (rem_name, _rem_args) in enumerate(final_entries[idx:], start=idx):
                    results.append({
                        "index": rem_idx,
                        "name": rem_name,
                        "ok": False,
                        "error": "Stopped before this call was made.",
                    })
                break
            _check_call_authority(lease, agent)
            if not _is_delegated_bridge_tool(name):
                results.append({
                    "index": idx,
                    "name": name,
                    "ok": False,
                    "error": f"'{name}' is not an MCP or hosted connector tool and cannot be invoked through this bridge.",
                })
                continue
            if is_connector_name(name):
                if parse_connector_name(name) is None:
                    results.append({
                        "index": idx,
                        "name": name,
                        "ok": False,
                        "error": f"'{name}' is not a valid connector tool name.",
                    })
                    continue
                if not has_connectors:
                    results.append({
                        "index": idx,
                        "name": name,
                        "ok": False,
                        "error": "Hosted connector tools are not available in this session.",
                    })
                    continue
            else:
                if name not in scoped_mcp_names:
                    results.append({
                        "index": idx,
                        "name": name,
                        "ok": False,
                        "error": f"'{name}' is not available in this session. Use tool_search to find available MCP tools.",
                    })
                    continue
                validation_err = validate_deferred_call_args(name, call_args)
                if validation_err is not None:
                    parsed_val = _parse_json_maybe(validation_err)
                    if isinstance(parsed_val, dict):
                        entry_out: dict[str, Any] = {
                            "index": idx,
                            "name": name,
                            "ok": False,
                            "error": parsed_val.get("error") or str(validation_err),
                        }
                        for extra_key in ("path", "constraint", "parameters", "hint"):
                            if extra_key in parsed_val:
                                entry_out[extra_key] = parsed_val[extra_key]
                        results.append(entry_out)
                    else:
                        results.append({
                            "index": idx,
                            "name": name,
                            "ok": False,
                            "error": str(validation_err),
                        })
                    continue

            try:
                raw_out = _handle_function_call(
                    name,
                    call_args,
                    task_id=lease.session_id,
                    session_id=lease.session_id,
                    turn_id=lease.turn_id,
                    tool_call_id=f"{lease.turn_id}:{idx}" if lease.turn_id else None,
                    enabled_toolsets=enabled_toolsets,
                    disabled_toolsets=disabled_toolsets,
                )
            except Exception as exc:  # health: allow BLE001 -- per-call error is redacted to a safe result without leaking secrets to logs
                logger.debug("delegated_mcp tool_call failed tool=%s type=%s", name, type(exc).__name__)
                safe_msg = redact_sensitive_text(str(exc), force=True) or "tool_execution_failed"
                results.append({
                    "index": idx,
                    "name": name,
                    "ok": False,
                    "error": safe_msg,
                })
                continue

            parsed_out = _parse_json_maybe(raw_out)
            if isinstance(parsed_out, dict) and parsed_out.get("error") is not None:
                results.append({
                    "index": idx,
                    "name": name,
                    "ok": False,
                    "error": parsed_out["error"],
                    "result": parsed_out,
                })
            else:
                results.append({
                    "index": idx,
                    "name": name,
                    "ok": True,
                    "result": parsed_out,
                })

        return json.dumps(
            {"ok": all(item.get("ok") is True for item in results), "results": results},
            ensure_ascii=False,
        )

    return _authorize_and_execute(lease, "tool_call", args, _exec)


_HANDLERS: dict[str, Callable[[Any, dict[str, Any]], str]] = {
    "memory": _memory,
    "session_context": _session_context,
    "session_search": _search,
    "delegate_task": _delegate,
    "cronjob_manage": _cron,
    "todo_list": _todo,
    "tool_search": _tool_search,
    "tool_describe": _tool_describe,
    "tool_call": _tool_call,
}


def invoke_session_tool(name: str, arguments: Any, lease: Any) -> str:
    """Run one session tool against ``lease``. The client does not choose identity."""
    if name not in _HANDLERS:
        label = name if isinstance(name, str) else "unknown"
        return tool_error(label, "invalid_arguments")
    if lease is None:
        return tool_error(name, "lease_required")
    prepared, error = _prepare(name, arguments)
    if error:
        return error
    assert prepared is not None
    return _HANDLERS[name](lease, prepared)


def _cron_parameters() -> dict[str, Any]:
    import copy

    from tools.cronjob_tools import CRONJOB_SCHEMA

    parameters = copy.deepcopy(CRONJOB_SCHEMA["parameters"])
    properties = parameters.get("properties") or {}
    for key in ("model", "provider", "base_url"):
        properties.pop(key, None)
    return parameters


def _schema_spec(
    name: str, schema: dict[str, Any], parameters: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """One registration tuple from a tool schema constant, optionally with filtered parameters."""
    return name, schema["description"], schema["parameters"] if parameters is None else parameters


def _tool_specs() -> list[tuple[str, str, dict[str, Any]]]:
    from tools.cronjob_tools import CRONJOB_SCHEMA
    from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA
    from tools.memory_tool import MEMORY_SCHEMA
    from tools.session_search_tool import SESSION_SEARCH_SCHEMA
    from tools.todo_tool import TODO_SCHEMA

    return [
        _schema_spec("memory", MEMORY_SCHEMA),
        (
            "session_context",
            "Read session context for this turn. Sections are identity, soul, memory, user, and workspace. No path argument.",
            SESSION_CONTEXT_PARAMETERS,
        ),
        _schema_spec("session_search", SESSION_SEARCH_SCHEMA),
        _schema_spec("delegate_task", DELEGATE_TASK_SCHEMA),
        _schema_spec("cronjob_manage", CRONJOB_SCHEMA, _cron_parameters()),
        _schema_spec("todo_list", TODO_SCHEMA),
        ("tool_search", _TOOL_SEARCH_DESCRIPTION, _TOOL_SEARCH_PARAMETERS),
        ("tool_describe", _TOOL_DESCRIBE_DESCRIPTION, _TOOL_DESCRIBE_PARAMETERS),
        ("tool_call", _TOOL_CALL_DESCRIPTION, _TOOL_CALL_PARAMETERS),
    ]


def register_session_tools(server: Any) -> None:
    """Register the canonical session tools in order. Schemas are not rebuilt."""

    def _make(tool_name: str) -> Callable[..., str]:
        def handler(**arguments: Any) -> str:
            return invoke_session_tool(tool_name, arguments, _LEASE.get())

        handler.__name__ = tool_name
        return handler

    for name, description, parameters in _tool_specs():
        register_passthrough_tool(
            server,
            name=name,
            description=description,
            parameters=parameters,
            handler=_make(name),
        )


def bind_lease(lease: Any) -> contextvars.Token:
    """Bind the lease the registered MCP handlers read. The front calls this."""
    return _LEASE.set(lease)
