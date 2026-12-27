"""Agent-level ("inline") tool executors shared by the sequential and concurrent tool paths.

These tools need live ``AIAgent`` state (stores, callbacks, session DB) and therefore
bypass the tool registry. Each executor is ``fn(agent, args, ctx) -> result``; the
table replaces two hand-maintained if/elif chains (``invoke_tool`` and
``execute_tool_calls_sequential``) that had drifted apart. Tool modules are imported
lazily at call time so ``patch("tools.x.y")`` in tests keeps working.

:func:`tool_route` is the single owner of "which handler runs tool name N on agent A"
(inline, context engine, memory provider or registry) for every executor and planner.
"""

from __future__ import annotations

import json
import logging
import threading
import weakref
from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from typing import Any, Callable, Dict, Optional, Tuple

from agent.prompt_cache_scope import conversation_id
from tools.arg_coercion import coerce_tool_args
from tools.arg_validation import call_with_arg_checks
from tools.registry import registry

logger = logging.getLogger(__name__)


def tool_hook_ids(agent, effective_task_id: str, tool_call_id: Optional[str]) -> dict[str, str]:
    """Identity kwargs every tool hook/middleware call carries (all coerced to ``""``)."""
    return {
        "task_id": effective_task_id or "",
        "session_id": getattr(agent, "session_id", "") or "",
        "tool_call_id": tool_call_id or "",
        "turn_id": getattr(agent, "_current_turn_id", "") or "",
        "api_request_id": getattr(agent, "_current_api_request_id", "") or "",
        "conversation_id": conversation_id(agent),
    }


def emit_on_tool_start(
    agent,
    *,
    function_name: str,
    function_args: dict,
    effective_task_id: str,
    tool_call_id: Optional[str],
    middleware_trace: Optional[list] = None,
) -> None:
    """Emit the non-blocking ``on_tool_start`` observer hook after authorization (fail-open)."""
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if not has_hook("on_tool_start"):
            return
        invoke_hook(
            "on_tool_start",
            tool_name=function_name,
            args=function_args if isinstance(function_args, dict) else {},
            **tool_hook_ids(agent, effective_task_id, tool_call_id),
            middleware_trace=list(middleware_trace or []),
        )
    except Exception as exc:  # health: allow BLE001 -- fail-open observer must never block tool execution
        logger.debug("on_tool_start hook error: %s", exc)


def emit_terminal_post_tool_call(
    agent,
    *,
    function_name: str,
    function_args: dict,
    result: Any,
    effective_task_id: str,
    tool_call_id: Optional[str],
    duration_ms: int = 0,
    status: Optional[str] = None,
    error_type: Optional[str] = None,
    error_message: Optional[str] = None,
    middleware_trace: Optional[list] = None,
    cancellation: Optional[dict] = None,
) -> None:
    """Emit the one terminal ``post_tool_call`` hook for a tool_call_id (best-effort)."""
    try:
        from tools.calls import _emit_post_tool_call_hook
        _emit_post_tool_call_hook(
            function_name=function_name,
            function_args=function_args,
            result=result,
            **tool_hook_ids(agent, effective_task_id, tool_call_id),
            duration_ms=duration_ms,
            status=status,
            error_type=error_type,
            error_message=error_message,
            middleware_trace=list(middleware_trace or []),
            cancellation=cancellation,
        )
    except Exception:
        pass


def apply_transform_tool_result(
    agent,
    *,
    function_name: str,
    function_args: dict,
    result: Any,
    effective_task_id: str,
    tool_call_id: Optional[str],
    duration_ms: int = 0,
) -> Any:
    """Apply ``transform_tool_result`` to an inline-dispatched tool's result.

    Registry tools get this inside ``handle_function_call``; inline executors never
    reach it, so the agent paths call the same helper (after the terminal
    ``post_tool_call``) to keep the hook's "every tool" contract. Fail-open."""
    try:
        from tools.calls import _apply_transform_tool_result_hook
        from tools.context import CallIds
        return _apply_transform_tool_result_hook(
            function_name, function_args, result, duration_ms,
            CallIds(**tool_hook_ids(agent, effective_task_id, tool_call_id)),
        )
    except Exception:
        return result


@dataclass
class InlineToolContext:
    """Per-call state an inline executor may need beyond its arguments."""

    effective_task_id: str
    tool_call_id: Optional[str] = None
    messages: Optional[list] = None


InlineToolExecutor = Callable[[Any, dict, InlineToolContext], Any]

# ``(kwarg, args_key)`` → ``args.get(key)``; ``(kwarg, args_key, default)`` → ``args.get(key, default)``.
_ArgSpec = tuple[Any, ...]


def _call_tool(module: str, func: str, args: dict, arg_specs: tuple[_ArgSpec, ...], **fixed: Any) -> Any:
    """Import ``module.func`` lazily and call it with args mapped per ``arg_specs`` plus ``fixed``."""
    fn = getattr(import_module(module), func)
    return fn(**{spec[0]: args.get(*spec[1:]) for spec in arg_specs}, **fixed)


def _tool(
    module: str, func: str, *arg_specs: _ArgSpec, **fixed: Callable[[Any, InlineToolContext], Any],
) -> InlineToolExecutor:
    """Executor calling ``module.func`` with mapped args plus ``fixed`` kwargs computed from ``(agent, ctx)``."""
    def _exec(agent, args: dict, ctx: InlineToolContext) -> Any:
        return _call_tool(module, func, args, arg_specs, **{k: f(agent, ctx) for k, f in fixed.items()})
    return _exec


# The in-app Browser bridge: one pane per chat, shared by its agent and its workers, so one request at a time.
_PREVIEW_CALLBACKS = ("read_preview_callback", "drive_preview_callback")
_PREVIEW_STOPPED = json.dumps({"success": False, "error": "Stopped before this reached the in-app browser; nothing was done."})
# session id -> its pane's lock. Keyed by the chat, not by an agent, which a model switch rebuilds while workers
# keep running; the entry lives as long as someone waits on it or holds it.
_preview_locks: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
_preview_locks_guard = threading.Lock()


def _preview_session(agent) -> str:
    return getattr(agent, "_preview_session_id", None) or str(getattr(agent, "session_id", "") or "")


def share_preview_bridge(parent, child) -> None:
    """Give a worker the chat's in-app Browser bridge."""
    child._preview_session_id = _preview_session(parent)
    for attr in _PREVIEW_CALLBACKS:
        setattr(child, attr, getattr(parent, attr, None))


def _gui_callback(agent, callback_attr: str):
    callback = getattr(agent, callback_attr, None)
    if callback is None or callback_attr not in _PREVIEW_CALLBACKS:
        return callback
    from tools.context import browser_caller_stopped, call_abandoned, is_interrupted

    def stopped() -> bool:
        abandoned = call_abandoned.get()
        return (bool(getattr(agent, "_interrupt_requested", False)) or is_interrupted()
                or (abandoned is not None and abandoned.is_set()))

    def one_at_a_time(*args, **kwargs):
        with _preview_locks_guard:
            lock = _preview_locks.setdefault(_preview_session(agent), threading.Lock())
        while not lock.acquire(timeout=0.1):
            if stopped():
                return _PREVIEW_STOPPED
        token = browser_caller_stopped.set(stopped)
        try:
            return _PREVIEW_STOPPED if stopped() else callback(*args, **kwargs)
        finally:
            browser_caller_stopped.reset(token)
            lock.release()
    return one_at_a_time


def _callback_tool(module: str, func: str, callback_attr: str, *arg_specs: _ArgSpec) -> InlineToolExecutor:
    """Executor for a GUI-callback tool: mapped args plus ``callback=_gui_callback(agent, callback_attr)``."""
    return _tool(module, func, *arg_specs, callback=lambda agent, ctx: _gui_callback(agent, callback_attr))


def _session_search(agent, args: dict, ctx: InlineToolContext) -> Any:
    session_db = agent._get_session_db_for_recall()
    if not session_db:
        from storage_user_copy import format_session_db_unavailable

        return json.dumps({"success": False, "error": format_session_db_unavailable()})
    return _call_tool(
        "tools.session_search_tool", "session_search", args,
        (
            ("query", "query", ""), ("role_filter", "role_filter"), ("limit", "limit"),
            ("session_id", "session_id"), ("around_message_id", "around_message_id"),
            ("window", "window", 5), ("sort", "sort"), ("profile", "profile"),
            ("detail", "detail", "adaptive"), ("after", "after"), ("before", "before"),
            ("exclude_session_ids", "exclude_session_ids"),
        ),
        db=session_db, persistence=getattr(agent, "persistence", None), current_session_id=agent.session_id,
    )


def _review_seen_memory(agent, ctx: InlineToolContext) -> Optional[dict[str, list[str]]]:
    """The saved entries a background review was shown, which are all it may change; None for a normal turn."""
    prompt = getattr(agent, "_cached_system_prompt", None)
    if getattr(agent, "_memory_write_origin", None) != "background_review" or not prompt:
        return None
    from agent.memory_delta import _known_entries  # health: allow PLC0415 -- only a review fork needs it
    return _known_entries(prompt, ctx.messages or [])


def _memory(agent, args: dict, ctx: InlineToolContext) -> Any:
    from tools.memory_tool_store import (
        consume_last_committed_scope_version,
        mask_memory_reply,
        reset_last_committed_scope_version,
    )

    reset_last_committed_scope_version()
    result = _call_tool(
        "tools.memory_tool", "memory_tool", args,
        (
            ("action", "action"), ("target", "target"), ("content", "content"),
            ("old_text", "old_text"), ("new_text", "new_text"), ("operations", "operations"),
        ),
        store=agent._memory_store, seen=_review_seen_memory(agent, ctx),
    )
    captured_version = consume_last_committed_scope_version()
    # Mirror built-in memory writes to external providers; gating lives in
    # MemoryManager.notify_memory_tool_write.
    if agent._memory_manager:
        store = agent._memory_store
        scope_version = captured_version
        if scope_version is None:
            committed_version = getattr(store, "committed_version", None)
            if callable(committed_version):
                scope_version = committed_version(str(args.get("target") or "memory"))
        agent._memory_manager.notify_memory_tool_write(
            result,
            args,
            build_metadata=lambda: agent._build_memory_write_metadata(
                task_id=ctx.effective_task_id,
                tool_call_id=ctx.tool_call_id,
            ),
            scope_version=scope_version,
        )
    return mask_memory_reply(result)


_read_preview = _callback_tool(
    "tools.read_preview_tool", "read_preview_tool", "read_preview_callback",
    ("start", "start"), ("count", "count"),
)


def _desktop_preview(agent, args: dict, ctx: InlineToolContext) -> Any:
    # action=read needs the GUI callback (agent-level); open/close go through the
    # registry handler like any other tool.
    if (args.get("action") or "").strip() == "read":
        return _read_preview(agent, args, ctx)
    from tools.preview_tool import _handle_preview

    return _handle_preview(args)


def _preview_is_default_vault_target(agent, task_id: str) -> bool:
    """An omitted ``browser_vault`` target means the in-app browser when this session can drive it (its
    ``drive_preview``, eager or deferred behind ``tool_call``) and has no managed browser page of its own:
    a Desktop agent that opened a page with browser_exec keeps filling that page."""
    names = getattr(agent, "valid_tool_names", ()) or ()
    preview = "drive_preview" in names
    if not preview and "tool_call" in names:
        from agent.tool_executor import _tool_search_scoped_names

        preview = "drive_preview" in _tool_search_scoped_names(agent)
    if not preview:
        return False
    from agent.browser_page_registry import backend_for_task
    from browser.session import session_for_task
    from browser.supervisor import SUPERVISOR_REGISTRY

    # A plugin backend (e.g. Camofox) holding the task's live page owns the fill: browser_vault's own
    # backend selection already picks it, so an omitted target must NOT be forced to preview over it.
    # A supervisor attached on demand by a dialog/frame probe is not a page this task drove (only
    # browser_exec / a targeted browser_cdp sets ``has_driven_page``), so it must not steal preview either.
    # A supervisor that closed its socket on idle still holds this task's tab (``_idle_tabs``): the fill
    # belongs to that tab, not to preview — but only while that tab is still THERE: the browser closing,
    # the override changing or the tab being closed must not pin the fill away from preview forever.
    # Fall to preview only when nothing else owns the page.
    supervisor = SUPERVISOR_REGISTRY.get(task_id)
    return (not session_for_task(task_id) and not (supervisor is not None and supervisor.has_driven_page)
            and not SUPERVISOR_REGISTRY.has_live_idle_tab(task_id)
            and backend_for_task(task_id) is None)


def _browser_vault(agent, args: dict, ctx: InlineToolContext) -> Any:
    # The preview transport is the agent's GUI callback, which registry dispatch never forwards.
    import tools.browser_vault_tool  # registers the real handler
    from tools.calls import _approval_observability, dispatch_registry
    from tools.context import CallIds

    task_id = ctx.effective_task_id or "default"
    if "target" not in args and (args.get("action") in ("fill", "save_login", "enter_code")
                                 and _preview_is_default_vault_target(agent, task_id)):
        args = {**args, "target": "preview"}
    # A plugin may override browser_vault: give its handler (and the approval prompts it raises)
    # the same session/turn identity the registry path in tools.calls._execute_tool binds. No
    # turn_origin: a plugin fork never holds an inline tool (plugin_session_fork.fork_tool_allowlist).
    ids = CallIds(**tool_hook_ids(agent, ctx.effective_task_id, ctx.tool_call_id))
    with _approval_observability(ids, "browser_vault"):
        return dispatch_registry("browser_vault", args, ids, {
            "task_id": ctx.effective_task_id, "session_id": ids.session_id, "conversation_id": ids.conversation_id,
            # Only the chat's own agent fills saved logins into the pane; a worker gets no credential path there.
            "preview_callback": (None if getattr(agent, "_delegate_depth", 0)
                                 else _gui_callback(agent, "drive_preview_callback")),
        })


def _manage_connections(agent, args: dict, ctx: InlineToolContext) -> Any:
    # The GUI callback lives on the agent; registry dispatch never forwards it.
    from tools.connectors import manage_connections
    from tools.connectors.gateway import config as gateway_config

    result = manage_connections(
        args, session_id=getattr(agent, "session_id", None), tool_call_id=ctx.tool_call_id,
        turn_id=getattr(agent, "_current_turn_id", None) or None,
        connection_callback=getattr(agent, "connection_callback", None),
        connectors_available=gateway_config.connectors_available,
        card_surface=getattr(agent, "platform", None) == "desktop",
    )
    _scope_in_connected_mcp_servers(agent, result)
    return result


def _scope_in_connected_mcp_servers(agent, result: Any) -> None:
    """Add the MCP servers this call connected to the agent's toolset selection.

    ``tool_describe``/``tool_call`` resolve names inside that selection, and it was fixed when the
    agent was built, so a server registered a moment ago is otherwise "not found" for the rest of
    the turn the result calls it available in. Only the selection changes; ``agent.tools`` does
    not, so the sent tool schema bytes stay the same."""
    enabled = getattr(agent, "enabled_toolsets", None)
    if enabled is None or "no_mcp" in enabled:  # None already means every toolset
        return
    try:
        targets = json.loads(result).get("targets") or []
    except (AttributeError, TypeError, ValueError):
        return
    connected = [
        str(t.get("name")) for t in targets
        if isinstance(t, dict) and t.get("kind") == "mcp" and t.get("state") == "connected"
        and (int(t.get("tool_count") or 0) > 0 or bool(t.get("tools")))
        and not t.get("disabled") and not t.get("removed")
    ]
    dropped = {
        str(t.get("name")) for t in targets
        if isinstance(t, dict) and t.get("kind") == "mcp" and t.get("state") == "connected"
        and (t.get("disabled") or t.get("removed"))
    }
    updated = [name for name in enabled if name not in dropped]
    added = [name for name in connected if name not in updated]
    if added or len(updated) != len(enabled):
        agent.enabled_toolsets = [*updated, *added]


def _manage_catalog(agent, args: dict, ctx: InlineToolContext) -> Any:
    # The card callback lives on the agent; only a desktop chat draws catalog rows.
    from tools.connectors.catalog_tool import manage_catalog

    return manage_catalog(
        args, session_id=getattr(agent, "session_id", None), tool_call_id=ctx.tool_call_id,
        connection_callback=getattr(agent, "connection_callback", None),
        card_surface=getattr(agent, "platform", None) == "desktop",
    )


def _setup_beat(agent, args: dict, ctx: InlineToolContext) -> Any:
    # The run record lives on the session row and the card callback on the agent. A card the user wrote
    # past ends the turn as a new message does: setup_beat runs inline (never parallel), so its result is
    # kept and the loop stops before the next model call.
    from agent.interrupt_control import _REASON_NEW_MESSAGE
    from tools.setup_beat_tool import setup_beat_tool

    return setup_beat_tool(
        args, db=getattr(agent, "_session_db", None), persistence=getattr(agent, "persistence", None),
        session_id=getattr(agent, "session_id", None) or "",
        tool_call_id=ctx.tool_call_id or "", callback=getattr(agent, "setup_beat_callback", None),
        end_turn=lambda: agent.interrupt(tool_reason=_REASON_NEW_MESSAGE),
    )


def _setup_mcp_shim(agent, args: dict, ctx: InlineToolContext) -> Any:
    # Replay shim for conversations whose cached prompt still names setup_mcp.
    # Not in _LEGACY_TOOL_ALIASES: inline tools bypass handle_function_call.
    return _manage_connections(agent, {
        "action": args.get("action", "enable"),
        "connectors": [{"name": args.get("server", ""), "mcp": True}],
    }, ctx)


def _serve_video_read(agent, args: dict, ctx: InlineToolContext) -> Any:
    """Serve only this agent's own client video_read route, resolving the id against this
    conversation's messages (a foreign or forged id is unknown)."""
    from agent.transports.codex import _is_openai_api_origin
    from agent.transports.video_read import model_reads_video, serve
    if not (getattr(agent, "api_mode", None) == "codex_responses"
            and _is_openai_api_origin(getattr(agent, "base_url", None))
            and model_reads_video(getattr(agent, "model", None))):
        return "Unknown video_id."
    # A turn rebuilt from the session DB holds its video as text; the request carried these parts instead.
    clips: dict = getattr(agent, "_clip_replay", None) or {}
    replayed = [{"role": "user", "content": parts} for parts in clips.get("parts", {}).values() if parts]
    return serve(args, [*(ctx.messages or ()), *replayed])


# Order is the historical if/elif order of ``execute_tool_calls_sequential``.
_RAW_INLINE_TOOL_EXECUTORS: dict[str, InlineToolExecutor] = {
    "todo_list": _tool(
        "tools.todo_tool", "todo_tool", ("todos", "todos"), ("merge", "merge", False),
        store=lambda agent, ctx: agent._todo_store,
    ),
    # Bot Mode teammate DM is injected, not registered: only a canonical Bot
    # Chat session carries the schema, and the tool re-gates on the title.
    "message_agent": _tool(
        "tools.message_agent_tool", "message_agent_tool", ("target", "target", ""), ("message", "message", ""),
        ("expects_reply", "expects_reply", True), ("cancel", "cancel", ""),
        ("constraints", "constraints", ""), ("expecting", "expecting", ""),
        task_id=lambda agent, ctx: ctx.effective_task_id, agent=lambda agent, ctx: agent,
    ),
    "session_search": _session_search,
    "memory": _memory,
    "clarify": _tool(
        "tools.clarify_tool", "clarify_tool", ("questions", "questions"),
        callback=lambda agent, ctx: agent.clarify_callback,
    ),
    "read_terminal": _callback_tool(
        "tools.read_terminal_tool", "read_terminal_tool", "read_terminal_callback",
        ("start_line", "start_line"), ("count", "count"),
    ),
    "desktop_preview": _desktop_preview,
    "browser_vault": _browser_vault,
    "drive_preview": _callback_tool(
        "tools.drive_preview_tool", "drive_preview_tool", "drive_preview_callback",
        ("action", "action", ""), ("ref", "ref"), ("selector", "selector"), ("text", "text"),
        ("key", "key"), ("submit", "submit"), ("amount", "amount"), ("to", "to"), ("limit", "max"),
        ("full", "full"), ("allow_shortcut", "allow_shortcut"),
    ),
    "annotate_preview": _callback_tool(
        "tools.annotate_preview_tool", "annotate_preview_tool", "drive_preview_callback",
        ("action", "action", "add"), ("ref", "ref"), ("selector", "selector"), ("label", "label"),
    ),
    "read_window_below": _callback_tool(
        "tools.read_window_tool", "read_window_below_tool", "read_window_below_callback",
    ),
    "gui_tour": _callback_tool(
        "tools.tour_tool", "tour_tool", "tour_callback",
        ("action", "action", ""), ("surface", "surface"), ("selector", "selector"), ("title", "title"),
        ("text", "text"), ("side", "side"), ("steps", "steps"), ("step_index", "step_index"),
        ("preset", "preset"),
    ),
    "set_theme": _callback_tool(
        "tools.set_theme_tool", "set_theme_tool", "theme_callback",
        ("accent", "accent"), ("mode", "mode"), ("layout", "layout"), ("picker", "picker"),
    ),
    "setup_beat": _setup_beat,
    "manage_connections": _manage_connections,
    "manage_catalog": _manage_catalog,
    "setup_mcp": _setup_mcp_shim,
    "delegate_task": lambda agent, args, ctx: agent._dispatch_delegate_task(args, request_id=ctx.tool_call_id),
    # Reserved: only GPT-6.3 Astra's client video_read items produce this call (agent/transports/video_read.py).
    "video_read": _serve_video_read,
}


def _coerced(name: str, executor: InlineToolExecutor) -> InlineToolExecutor:
    # The hosted allowlist is not repeated here: every executor path reaches this table only
    # through ``tool_executor._dispatch_authorized_once``, which refuses first.
    def _exec(agent, args: dict, ctx: InlineToolContext) -> Any:
        return call_with_arg_checks(
            registry.get_entry(name), coerce_tool_args(name, args), lambda checked: executor(agent, checked, ctx))
    return _exec


INLINE_TOOL_EXECUTORS: dict[str, InlineToolExecutor] = {
    name: _coerced(name, executor) for name, executor in _RAW_INLINE_TOOL_EXECUTORS.items()
}

class ToolRoute(str, Enum):
    """Which handler runs a tool name on an agent. Values are the ``pre_registry_route`` kinds."""

    INLINE = "inline"
    CONTEXT_ENGINE = "context_engine"
    MEMORY_PROVIDER = "memory_provider"
    REGISTRY = "registry"


# Routes whose handler is an agent's provider rather than the schema owner the registry knows:
# the registry's parallel safety and side-effect facts do not transfer to them.
PROVIDER_ROUTES = frozenset({ToolRoute.CONTEXT_ENGINE, ToolRoute.MEMORY_PROVIDER})


def tool_route(agent: Any, function_name: str) -> ToolRoute:
    """The one answer to "which handler runs ``function_name`` on ``agent``", read by the sequential
    and concurrent executors, the batch planner, invalid-args recovery and plugin forks alike.
    Precedence: agent-level tools, then the agent's context-engine tools, then its claimed
    memory-provider tools, then the registry. Executors differ only in scheduling and display."""
    if function_name in INLINE_TOOL_EXECUTORS:
        return ToolRoute.INLINE
    if agent is not None and is_context_engine_tool(agent, function_name):
        return ToolRoute.CONTEXT_ENGINE
    if agent is not None and is_memory_provider_tool(agent, function_name):
        return ToolRoute.MEMORY_PROVIDER
    return ToolRoute.REGISTRY


def _context_engine_executor(name: str) -> InlineToolExecutor:
    return lambda agent, args, ctx: agent.context_compressor.handle_tool_call(name, args, messages=ctx.messages)


def _memory_provider_executor(name: str) -> InlineToolExecutor:
    # Memory-provider tools (hindsight_retain, honcho_search, ...) are not in the registry.
    return lambda agent, args, ctx: dispatch_memory_provider_tool(agent, name, args)


_ROUTE_EXECUTORS: dict[ToolRoute, Callable[[str], InlineToolExecutor]] = {
    ToolRoute.INLINE: INLINE_TOOL_EXECUTORS.__getitem__,
    ToolRoute.CONTEXT_ENGINE: _context_engine_executor,
    ToolRoute.MEMORY_PROVIDER: _memory_provider_executor,
}


def resolve_tool_executor(agent: Any, function_name: str) -> tuple[ToolRoute, Optional[InlineToolExecutor]]:
    """``(route, executor)`` for one call; the executor is None for ``REGISTRY`` (the caller
    dispatches through ``tools.calls.handle_function_call``)."""
    route = tool_route(agent, function_name)
    make = _ROUTE_EXECUTORS.get(route)
    return route, (make(function_name) if make is not None else None)


def _agent_owns_memory_provider_tool(agent: Any, function_name: str) -> bool:
    memory_manager = getattr(agent, "_memory_manager", None)
    claimed = getattr(agent, "_memory_provider_tool_names", None)
    if not memory_manager or not isinstance(claimed, (set, frozenset)):
        return False
    has_tool = getattr(memory_manager, "has_tool", None)
    return callable(has_tool) and function_name in claimed and has_tool(function_name) is True


def _borrowed_memory_provider_handler(agent: Any, function_name: str) -> Optional[Callable[[dict[str, Any]], Any]]:
    handlers = getattr(agent, "_borrowed_memory_provider_tools", None)
    if not isinstance(handlers, dict):
        return None
    handler = handlers.get(function_name)
    return handler if callable(handler) else None


def is_memory_provider_tool(agent, function_name: str) -> bool:
    """Claim fact: the agent's memory provider (or a fork's borrowed handler) serves ``function_name``
    (read by :func:`tool_route`). Only names in the agent's published claim set or its borrowed
    handler table count; an agent with neither claims nothing."""
    return _agent_owns_memory_provider_tool(agent, function_name) or (
        _borrowed_memory_provider_handler(agent, function_name) is not None
    )


def dispatch_memory_provider_tool(agent, function_name: str, args: dict[str, Any]) -> Any:
    """Dispatch a memory-provider tool call via the agent's manager or a fork's borrowed handler."""
    if _agent_owns_memory_provider_tool(agent, function_name):
        return agent._memory_manager.handle_tool_call(
            function_name,
            args,
            caller_gsk=(getattr(agent, "_gateway_session_key", "") or ""),
        )
    if (handler := _borrowed_memory_provider_handler(agent, function_name)) is not None:
        return handler(args)
    raise RuntimeError(f"No memory provider handles tool '{function_name}'")


def is_context_engine_tool(agent, function_name: str) -> bool:
    """Claim fact: the agent's context engine serves ``function_name`` (read by :func:`tool_route`)."""
    names = getattr(agent, "_context_engine_tool_names", None)
    return bool(names) and function_name in names


def pre_registry_route(function_name: str, agent: Any = None) -> Optional[str]:
    """Which seam dispatches ``function_name`` instead of its tool-registry handler on some path
    (``tools.calls.handle_function_call`` or the agent executors), or None when every path reaches
    the registry handler: ``alias``, ``bridge``, ``connector`` (registry-side seams), or the
    :func:`tool_route` kind (``inline``, and with ``agent`` also ``context_engine`` /
    ``memory_provider``). A registration under such a name never runs its own handler there."""
    from tools.calls import _LEGACY_TOOL_ALIASES
    from tools.connectors import is_connector_name
    from tools.deferral import is_bridge_tool

    if function_name in _LEGACY_TOOL_ALIASES:
        return "alias"
    if is_bridge_tool(function_name):
        return "bridge"
    route = tool_route(agent, function_name)
    if route is ToolRoute.INLINE:
        return route.value
    if is_connector_name(function_name):
        return "connector"
    return None if route is ToolRoute.REGISTRY else route.value
