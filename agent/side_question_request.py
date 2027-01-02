"""One text-only request on a detached cache-parity fork of the live session agent, for plugins
(``ctx.side_question``).

The fork replays the turn snapshot captured at finalization (system prompt, ``tools[]``,
messages) verbatim plus one user prompt, so the request reads the parent's warm prompt cache.
It runs the turn loop's own request phases (assembly, the payload build with its LLM
middleware, ``perform_api_call``) exactly once: no tool dispatch (tool calls in the response
are dropped), no retries, no fallback model, no compression, no persistence. Like any other
side call it reports through ``pre/post_auxiliary_call`` (``aux_task="plugin_side_question"``
plus the asking ``plugin_id``), never the turn-scoped ``pre/post_api_request``, and its usage is
billed to the session the token was issued for as ``plugin_side_question:<plugin_id>`` (``/btw``
keeps ``side_question``).
"""

from __future__ import annotations

import contextvars
import copy
import logging
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.turn_surface_tools import request_tools

logger = logging.getLogger(__name__)

SIDE_QUESTION_ORIGIN = "side_question"
# Hook/usage task for plugin side questions, distinct from /btw's ``side_question``.
PLUGIN_SIDE_QUESTION_TASK = "plugin_side_question"

# Tool entries the client executes; any other ``type`` (Responses ``web_search``, Anthropic
# ``web_search_20250305``, ...) runs server-side and could act without Hermes seeing it.
_CLIENT_TOOL_TYPES = frozenset({"function", "custom"})
# OpenRouter request plugins that only pick the model; anything else (``web``, ...) executes.
_ROUTING_ONLY_OPENROUTER_PLUGINS = frozenset({"pareto-router"})

# How often a request with a ``cancel_event`` checks whether it already finished.
_CANCEL_POLL_SECONDS = 0.5


@dataclass(frozen=True)
class SideQuestionCapture:
    """The parent's request inputs frozen at turn finalization (the live parent moves on).
    ``parent_ref`` is weak: a lease must not keep an evicted session's agent alive."""

    parent_ref: Any  # weakref.ref[AIAgent]
    messages: list[dict[str, Any]]
    system_prompt: Optional[str]
    system_prompt_static: Optional[str]
    tools: list[dict[str, Any]]
    session_id: str
    turn_id: str
    runtime: tuple  # runtime_key(parent) at capture
    context: contextvars.Context = field(repr=False)


def runtime_key(agent: Any) -> tuple:
    """What decides which model the fork talks to and how: a turn routed elsewhere (voice chat)
    restores the main runtime after ``post_llm_call``, and the captured prompt must not go out
    on it."""
    return tuple(getattr(agent, name, None) for name in ("model", "provider", "base_url", "api_mode", "reasoning_config"))


def capture_turn(agent: Any, messages: list[dict[str, Any]], turn_id: str) -> SideQuestionCapture:
    """Freeze the finished turn's request inputs. Turn thread only: the captured context binds
    that turn's profile and secret scope wherever the side request later runs."""
    return SideQuestionCapture(
        parent_ref=weakref.ref(agent),
        messages=copy.deepcopy(messages),
        system_prompt=agent._cached_system_prompt,
        system_prompt_static=getattr(agent, "_cached_system_prompt_static", None),
        tools=copy.deepcopy(request_tools(agent, agent.tools) or []),
        session_id=agent.session_id,
        turn_id=turn_id,
        runtime=runtime_key(agent),
        context=contextvars.copy_context(),
    )


@dataclass
class _Audit:
    plugin_id: str
    task: str = PLUGIN_SIDE_QUESTION_TASK
    started: float = field(default_factory=time.monotonic)
    outcome: str = "error"
    usage: dict[str, Any] = field(default_factory=dict)


def _process_runs_own_tools(provider: str) -> bool:
    """Whether an external-process provider's CLI may execute tools itself. A user's argv override replaces the
    whole argv, and with it whatever turned the CLI's tools off, so the profile's word no longer holds."""
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    args_env_var = getattr(profile, "process_args_env_var", "")
    return getattr(profile, "process_runs_own_tools", True) or bool(args_env_var and os.getenv(args_env_var, "").strip())


def _agent_provider_refusal(agent: Any) -> Optional[str]:
    """Why ``agent``'s runtime cannot serve a text-only side request, or None.

    MoA fans out to advisor models; an agent-as-provider (ACP CLI shim, external-process
    provider, codex app-server, a client declaring ``SUPPORTS_HERMES_TOOL_CALLS = False``)
    runs its own tools on the remote side, which no client-side drop can stop. An external
    process whose profile declares ``process_runs_own_tools = False`` has none to run."""
    from agent.background_review import _parent_can_emit_tool_calls
    from hermes_cli.runtime_provider_backends import _is_external_process_provider

    if agent.provider == "moa":
        return "moa"
    if (
        str(agent.base_url or "").lower().startswith(("acp://", "acp+tcp://"))
        or agent.api_mode == "codex_app_server"
        or (_is_external_process_provider(agent.provider) and _process_runs_own_tools(agent.provider))
        or not _parent_can_emit_tool_calls(agent)
    ):
        return "agent_provider"
    return None


def has_server_side_tools(api_kwargs: dict[str, Any]) -> bool:
    """True when the FINAL request asks the provider to execute something itself: a tool entry
    with a non-client ``type`` (transports rewrite client tools, e.g. Codex/xAI swap a client
    ``web_search`` for ``{"type": "web_search"}``), OpenAI ``web_search_options``, or an
    OpenRouter plugin other than a routing-only one."""
    raw_extra = api_kwargs.get("extra_body")
    extra_body: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
    # ``request_overrides`` land in extra_body, whose ``tools`` the SDK merge sends over the top level.
    for tool in [*(api_kwargs.get("tools") or ()), *(extra_body.get("tools") or ())]:
        tool_type = tool.get("type") if isinstance(tool, dict) else None
        if tool_type and tool_type not in _CLIENT_TOOL_TYPES:
            return True
    if "web_search_options" in api_kwargs or "web_search_options" in extra_body:
        return True
    plugins = [*(api_kwargs.get("plugins") or ()), *(extra_body.get("plugins") or ())]
    return any(not (isinstance(p, dict) and p.get("id") in _ROUTING_ONLY_OPENROUTER_PLUGINS) for p in plugins)


def _build_fork(parent: Any, capture: SideQuestionCapture) -> Any:
    """A never-routed cache-parity fork pinned to the captured request inputs."""
    from agent.anthropic_thinking_replay import inherit_rejected_thinking
    from agent.background_review import build_cache_parity_fork

    # task_cfg={} = never route: the side question must hit the parent's warm cache.
    fork, _rt, _routed = build_cache_parity_fork(
        parent, {}, max_iterations=1, write_origin=SIDE_QUESTION_ORIGIN,
    )
    fork._cached_system_prompt = capture.system_prompt
    # The static tier decides where the system-prompt cache breakpoint splits; rebuilding it on
    # the fork re-reads prompt files and can land the marker elsewhere.
    fork._cached_system_prompt_static = capture.system_prompt_static
    fork.tools = capture.tools
    fork.valid_tool_names = {tool["function"]["name"] for tool in capture.tools}
    fork.session_id = capture.session_id
    inherit_rejected_thinking(fork, parent)
    return fork


# Responses models on api.openai.com that take a ``configuration_update`` input item: an effort
# change after the replayed prefix that leaves it, and the request-level ``reasoning``, untouched.
# Changing ``reasoning.effort`` itself rewrites hidden instructions and misses the cache.
_CONFIGURATION_UPDATE_FAMILIES = frozenset({"gpt-6"})
_AT_MOST_LOW = frozenset({"none", "minimal", "low"})


def _append_effort_update(fork: Any, api_kwargs: dict[str, Any], effort: str) -> bool:
    """Ask for ``effort`` on this request without touching its cached prefix: a trailing
    ``configuration_update`` item, where the model takes one and the turn reasoned harder. False
    everywhere else; the request then keeps the turn's effort (the cache matters more)."""
    from agent.codex_responses_adapter import openai_reasoning_family
    from agent.transports.codex import _is_openai_api_origin

    items, reasoning = api_kwargs.get("input"), api_kwargs.get("reasoning")
    if (fork.api_mode != "codex_responses" or not _is_openai_api_origin(fork.base_url)
            or openai_reasoning_family(api_kwargs.get("model")) not in _CONFIGURATION_UPDATE_FAMILIES
            or not isinstance(items, list) or not isinstance(reasoning, dict)
            or str(reasoning.get("effort") or "").lower() in _AT_MOST_LOW):
        return False
    items.append({"type": "configuration_update", "reasoning": {"effort": effort}})
    return True


def _strip_trailing_cache_control(api_kwargs: dict[str, Any]) -> bool:
    """Drop ``cache_control`` from the final (throwaway) user message so the provider reads the
    cached prefix without paying a cache-write surcharge on a prompt no future turn will send."""
    messages = api_kwargs.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return False
    tail = messages[-1]
    removed = tail.pop("cache_control", None) is not None
    content = tail.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.pop("cache_control", None) is not None:
                removed = True
    return removed


def _send(fork: Any, capture: SideQuestionCapture, prompt: str, audit: _Audit,
          reasoning_effort: Optional[str] = None, skip_cache_write: bool = False) -> Any:
    """Assemble, build and perform ONE request on the fork; the normalized reply, or None on
    refusal / a cancelled call."""
    from agent import relay_llm
    from agent.auxiliary_hooks import finish_aux_call_hooks, start_aux_call_hooks
    from agent.prompt_cache_clock import sent_write_tier
    from agent.side_question import trim_snapshot_for_fork
    from agent.turn_api_call import perform_api_call
    from agent.turn_api_request import build_request_payload
    from agent.turn_context import _PER_TURN_RESET_STATE
    from agent.turn_request_assembly import assemble_api_request
    from agent.turn_retry_state import TurnRetryState
    from agent.turn_truncation import normalize_response_for_agent
    from agent.turn_usage import record_response_usage

    turn_id = f"{capture.turn_id}:{SIDE_QUESTION_ORIGIN}"
    task_id = str(uuid.uuid4())
    api_request_id = f"{turn_id}:api:1"
    # Turn state a fork that never ran a turn lacks: the per-turn counters the request phases
    # read, the replay-canonicalization clock (build_api_messages), the ids middleware and relay
    # key on, and a non-streaming transport.
    for name, value in _PER_TURN_RESET_STATE:
        setattr(fork, name, value)
    fork._current_turn_timestamp = time.time()
    fork._current_turn_id, fork._current_task_id, fork._current_api_request_id = turn_id, task_id, api_request_id
    fork._disable_streaming = True

    messages = trim_snapshot_for_fork(capture.messages) + [{"role": "user", "content": prompt}]
    assembled = assemble_api_request(
        fork, messages=messages, current_turn_user_idx=len(messages) - 1, _ext_prefetch_cache=None,
        _plugin_user_context=None, active_system_prompt=fork._cached_system_prompt,
        pending_moa_prepared_request=None, request_logger=logger,
    )
    built = build_request_payload(
        fork, api_messages=assembled.api_messages, _moa_prepared_request=None,
        tools_for_api=assembled.tools_for_api, system_message=None, api_call_count=1,
        api_request_id=api_request_id, effective_task_id=task_id, turn_id=turn_id,
    )
    if has_server_side_tools(built.api_kwargs):
        audit.outcome = "refused:server_side_tools"
        return None
    if skip_cache_write:
        _strip_trailing_cache_control(built.api_kwargs)
    if reasoning_effort:
        _append_effort_update(fork, built.api_kwargs, reasoning_effort)
    hooks = start_aux_call_hooks(
        aux_task=audit.task, metadata={"api_request_id": api_request_id, "plugin_id": audit.plugin_id},
        client=fork.client,
        kwargs=built.api_kwargs, provider=str(fork.provider or ""), model=str(fork.model or ""),
        api_mode=str(fork.api_mode or ""), streaming=False,
    )
    api_start_time = time.time()
    # One hook bracket around the whole attempt: a reply that fails after the provider returned
    # (accounting, normalization) still closes the observer's pre_auxiliary_call with its error.
    try:
        verdict = perform_api_call(
            fork, api_kwargs=built.api_kwargs, _original_api_kwargs=built._original_api_kwargs,
            _llm_middleware_trace=built._llm_middleware_trace, _moa_prepared_request=None,
            _retry=TurnRetryState(), thinking_spinner=None, retry_count=0, api_call_count=1,
            api_request_id=api_request_id, effective_task_id=task_id, turn_id=turn_id, interrupted=False,
        )
        response = None if verdict.action == "break" else verdict.response
        if response is not None:
            record_response_usage(
                fork, response, messages=messages, api_call_count=1,
                api_duration=time.time() - api_start_time, compression_attempts=0, max_compression_attempts=0,
            )
            assistant_message = normalize_response_for_agent(fork, response)
            _override_incomplete_or_refusal_finish(response, assistant_message)
            # The reply is in the transport's native shape: observers get the normalized view.
            normalized = (assistant_message, assistant_message.finish_reason,
                          fork._usage_summary_for_api_request_hook(response, write_tier=sent_write_tier(fork)))
    except BaseException as exc:
        finish_aux_call_hooks(hooks, error=exc)
        relay_llm.complete_logical_call(api_request_id, outcome="failed")
        raise
    if response is None:
        finish_aux_call_hooks(hooks, error=InterruptedError("side question cancelled"))
        relay_llm.complete_logical_call(api_request_id, outcome="cancelled")
        audit.outcome = "error"
        return None
    relay_llm.complete_logical_call(api_request_id, outcome="success")
    finish_aux_call_hooks(hooks, response, normalized=normalized)
    return assistant_message


def _override_incomplete_or_refusal_finish(response: Any, assistant_message: Any) -> None:
    """Ensure Responses ``status="incomplete"``, Responses ``refusal`` parts, and Chat ``message.refusal``
    never present ``finish_reason == "stop"`` to ``accept`` callbacks."""
    if assistant_message.finish_reason != "stop":
        return
    if (isinstance(assistant_message.provider_data, dict)
            and assistant_message.provider_data.get("refusal")):
        assistant_message.finish_reason = "refusal"
        return
    try:
        status = response["status"] if isinstance(response, dict) else response.status
    except (AttributeError, KeyError, TypeError):
        status = None
    if status == "incomplete":
        assistant_message.finish_reason = "incomplete"
        return
    try:
        output = response["output"] if isinstance(response, dict) else response.output
    except (AttributeError, KeyError, TypeError):
        output = None
    if isinstance(output, list):
        for item in output:
            try:
                parts = item["content"] if isinstance(item, dict) else item.content
            except (AttributeError, KeyError, TypeError):
                parts = None
            if not isinstance(parts, list):
                continue
            for part in parts:
                try:
                    ptype = part["type"] if isinstance(part, dict) else part.type
                except (AttributeError, KeyError, TypeError):
                    ptype = None
                if ptype == "refusal":
                    assistant_message.finish_reason = "refusal"
                    return


def _answer_text(fork: Any, assistant_message: Any) -> Optional[str]:
    """Visible text of the reply; its ``tool_calls`` are dropped, never dispatched."""
    from session_rules.turns import flatten_message_text

    content = assistant_message.content
    text = content if isinstance(content, str) else flatten_message_text(content)
    return fork._strip_think_blocks(text or "").strip() or None


def _log_audit(audit: _Audit) -> None:
    usage = audit.usage
    logger.info(
        "%s plugin=%s outcome=%s calls=%d in=%d cache_read=%d cache_write=%d out=%d latency=%.1fs",
        audit.task, audit.plugin_id or "?", audit.outcome,
        *(int(usage.get(key) or 0) for key in (
            "api_calls", "input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")),
        time.monotonic() - audit.started,
    )


def ask_text_only(
    capture: SideQuestionCapture, prompt: str, *, plugin_id: str = "", timeout: float = 15.0,
    task: str = PLUGIN_SIDE_QUESTION_TASK, reasoning_effort: Optional[str] = None,
    skip_cache_write: bool = False, stop_with_parent: bool = False,
    cancel_event: Optional[threading.Event] = None, accept: Optional[Callable[[Any, str], bool]] = None,
) -> Optional[str]:
    """Ask the session's own agent ``prompt`` after the captured turn; its text answer or None.
    ``task`` names the request in the auxiliary hooks, the audit line and the session's usage
    (``<task>:<plugin_id>`` for a plugin).

    None on refusal (MoA, agent-as-provider, server-side tools in the final request), timeout,
    provider error or an empty / tool-call-only reply. The request parameters (tools, reasoning,
    max_tokens, tool_choice) are the parent's verbatim: changing any of them changes the cache
    key, and an inherited thinking budget 400s against a smaller max_tokens. ``reasoning_effort``
    asks for a lower effort only where that leaves the cached prefix intact
    (:func:`_append_effort_update`); elsewhere the request keeps the turn's. ``stop_with_parent``: the
    parent's turn waits for this answer, so a Stop there ends the request too. ``cancel_event`` ends it when
    set. ``accept(reply, text)`` judges the normalized reply (its ``finish_reason``, ``tool_calls``) before
    only the text is left; False answers None."""
    from agent.background_review import release_cache_parity_fork
    from agent.memory_provider import spawn_context_thread
    from agent.plugin_session_fork import _track_child
    from agent.turn_facade import bind_detached_fork_origin

    audit = _Audit(plugin_id, task)
    parent = capture.parent_ref()
    refusal = "parent_gone" if parent is None else _agent_provider_refusal(parent)
    if refusal is not None:
        audit.outcome = f"refused:{refusal}"
        _log_audit(audit)
        return None
    fork = None
    built: list = []  # the fork once built, for the timer
    timed_out = threading.Event()
    finished = threading.Event()

    def _on_cancel(cancelled: threading.Event) -> None:
        while not finished.is_set():
            if cancelled.wait(_CANCEL_POLL_SECONDS):
                for target in built:
                    target.interrupt(None, tool_reason="side question cancelled")
                return

    def _on_timeout() -> None:
        timed_out.set()
        # Soft interrupt with a system reason: aborts the in-flight request without being
        # recorded as a user Stop.
        for target in built:
            target.interrupt(None, tool_reason="side question timed out")

    # The budget starts before the build: runtime resolution (credentials, client setup) is part
    # of the caller's wait. A build cannot be interrupted, so one that outlasts the budget is
    # caught right after it and sends nothing.
    timer = threading.Timer(timeout, _on_timeout)
    timer.daemon = True
    timer.start()
    try:
        fork = _build_fork(parent, capture)
        built.append(fork)
        if stop_with_parent:
            _track_child(parent, fork, register=True)
            if getattr(parent, "_interrupt_requested", False) is True:  # stopped while the fork was built
                audit.outcome = "stopped"
                return None
        if timed_out.is_set():
            audit.outcome = "timeout"
            return None
        if cancel_event is not None:
            if cancel_event.is_set():  # cancelled while the fork was built
                audit.outcome = "cancelled"
                return None
            spawn_context_thread(_on_cancel, name="side-question-cancel", args=(cancel_event,)).start()
        if runtime_key(parent) != capture.runtime:
            audit.outcome = "refused:runtime_changed"
            return None
        # Plugin side questions skip run_conversation(), but still fire auxiliary hooks.
        with bind_detached_fork_origin(SIDE_QUESTION_ORIGIN):
            assistant_message = _send(fork, capture, prompt, audit, reasoning_effort, skip_cache_write)
        if assistant_message is None:
            return None
        answer = _answer_text(fork, assistant_message)
        if answer and accept is not None and not accept(assistant_message, answer):
            audit.outcome = "rejected"
            return None
        audit.outcome = "ok" if answer else "empty"
        return answer
    except Exception:
        # Boundary: a plugin's side question returns None, it never raises into the plugin.
        audit.outcome = "timeout" if timed_out.is_set() else "error"
        logger.warning("side question %s (plugin=%s)", audit.outcome, plugin_id or "?", exc_info=True)
        return None
    finally:
        timer.cancel()
        finished.set()
        if fork is not None:
            if stop_with_parent:
                _track_child(parent, fork, register=False)
            # Billed to the session the token was issued for: the parent's id may have rotated
            # (``/compress``, a session reset) since the turn ended.
            audit.usage = release_cache_parity_fork(
                parent, fork, task=f"{task}:{plugin_id}" if plugin_id else task,
                session_id=capture.session_id)
        _log_audit(audit)
