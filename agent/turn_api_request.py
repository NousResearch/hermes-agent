"""Per-attempt request assembly for the conversation turn's retry loop: re-apply the
reasoning echo pad and prompt-cache decoration for the CURRENT provider (a fallback may
differ from the primary), build ``api_kwargs``, run the surrogate/ASCII chokepoints, Codex
preflight, OpenRouter cache bypass, provider per-request headers, the LLM request middleware,
the ``pre_api_request`` hook and the debug dump. Nothing here imports
``agent.conversation_loop`` at module level.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import time
from typing import Any

from agent.message_sanitization import sanitize_outbound_kwargs, strip_images_for_rejecting_model
from agent.compaction.modes.prepared import has_deferred_prepared_guard, note_main_request, note_output_reserve
from agent.prompt_cache_lifecycle import cancel_prompt_cache_warming, start_in_flight_prompt_cache_warming
from agent.prompt_cache_lifecycle.miss import sent_body, stage_request as stage_cache_miss_request
from agent.turn_surface_tools import request_tools
from agent.turn_truncation import append_continuation_nudge, has_open_fragment, supports_open_length_continuation
from hermes_cli.observability.shared_metrics_efficiency import observe_request_prefix, observe_request_tools
from utils import env_var_enabled

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class ApiRequestBuild:
    """Always ``action == "fallthrough"``; the fields are the request-local values the caller
    rebinds for the attempt."""

    action: str
    api_messages: Any
    _moa_prepared_request: Any
    tools_for_api: Any
    api_kwargs: Any
    _original_api_kwargs: Any
    _llm_middleware_trace: Any


def _set_extra_header(api_kwargs: Any, key: str, value: str) -> None:
    """Copy-on-write header set (the dict may be shared with the transport's defaults)."""
    _xh = dict(api_kwargs.get("extra_headers") or {})
    _xh[key] = value
    api_kwargs["extra_headers"] = _xh


def _apply_user_turn_request_headers(agent: Any, api_kwargs: Any) -> None:
    """Provider per-request headers (turn attribution). Only the first payload built in a user turn (the
    first attempt of its first API call) is user-initiated, and it consumes the turn flag exactly once,
    whatever the route answers (or if its hook fails). Every later build of the turn (a 429/5xx retry, a
    fallback activation, a tool-loop follow-up) gets the route's default: the historical billing
    behaviour, kept on purpose."""
    if not getattr(agent, "_is_user_initiated_turn", False):
        return
    agent._is_user_initiated_turn = False
    from agent.provider_route_hooks import route_answer
    _request_headers = route_answer(
        "request_headers", provider=agent.provider or "", base_url=agent.base_url or "",
        model=agent.model or "", user_initiated=True, scope=agent)
    for _key, _value in (_request_headers or {}).items():
        _set_extra_header(api_kwargs, _key, _value)


def _fire_pre_api_request_hook(
    agent: Any, api_kwargs: Any, api_messages: Any, _llm_middleware_trace: Any, *, messages: Any,
    original_user_message: Any, approx_tokens: Any, total_chars: Any, retry_count: Any,
    api_call_count: Any, api_request_id: Any, api_start_time: Any, effective_task_id: Any,
    turn_id: Any,
) -> None:
    from agent.auxiliary_hooks import begin_loop_aux_attempt
    from agent.conversation_loop import _system_prompt_for_hooks

    if begin_loop_aux_attempt(agent, api_kwargs, api_request_id):
        return  # a plugin session fork: auxiliary work, never a turn request
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook as _invoke_hook
        if has_hook("pre_api_request"):
            request_messages = api_kwargs.get("messages")
            if not isinstance(request_messages, list):
                request_messages = api_kwargs.get("input")
            if not isinstance(request_messages, list):
                request_messages = api_messages
            # Shallow copies: plugins may retain the lists; deepcopy is costly.
            # ``request_messages``/``conversation_history`` are raw langfuse passthroughs.
            # Anthropic (``system``) and Responses/Codex (``instructions``) move the system
            # prompt out of messages; pass it for observability.
            _invoke_hook(
                "pre_api_request",
                task_id=effective_task_id,
                turn_id=turn_id,
                api_request_id=api_request_id,
                session_id=agent.session_id or "",
                user_message=original_user_message,
                conversation_history=list(messages),
                platform=agent.platform or "",
                model=agent.model,
                provider=agent.provider,
                base_url=agent.base_url,
                api_mode=agent.api_mode,
                api_call_count=api_call_count,
                retry_count=retry_count,
                request_messages=list(request_messages) if isinstance(request_messages, list) else [],
                system_prompt=_system_prompt_for_hooks(api_kwargs, request_messages),
                message_count=len(api_messages),
                tool_count=len(request_tools(agent, agent.tools) or []),
                approx_input_tokens=approx_tokens,
                request_char_count=total_chars,
                max_tokens=agent.max_tokens,
                started_at=api_start_time,
                middleware_trace=list(_llm_middleware_trace),
                request=agent._api_request_payload_for_hook(api_kwargs),
            )
    except Exception:
        pass


def build_planned_kwargs(agent, api_messages, tools_for_api):
    """Build and scrub the planned request for a loop turn or its iteration-limit summary."""
    if tools_for_api == agent.tools:
        api_kwargs = agent._build_api_kwargs(api_messages)
    else:
        api_kwargs = agent._build_api_kwargs(api_messages, tools_for_api=tools_for_api)
    # This walk covers the non-message parts of the payload (tool descriptions,
    # extra_body, kwargs strings) — see sanitize_outbound_kwargs for the #50959 rationale.
    sanitize_outbound_kwargs(agent, api_kwargs)
    return api_kwargs


class RequestDeferred(Exception):
    """A main-turn request that no longer fits while its session's background compression runs."""


def build_request_payload(
    agent: Any, *, api_messages: Any, _moa_prepared_request: Any, tools_for_api: Any,
    system_message: Any, api_call_count: Any, api_request_id: Any, effective_task_id: Any,
    turn_id: Any, deferred_pressure: int | None = None, prefill: bool = False,
) -> ApiRequestBuild:
    """The provider payload through the LLM request middleware, with no turn hook fired: the
    turn loop's :func:`build_api_request` and off-turn side requests (``ctx.side_question``,
    which reports through ``pre/post_auxiliary_call``) share it. Only the main turn passes
    ``deferred_pressure``; it raises :class:`RequestDeferred` before any send effect."""
    from agent.conversation_loop import _redecorate_prompt_cache_for_provider

    # The real request about to go out refreshes the cache entry itself.
    cancel_prompt_cache_warming(agent, "new request in flight")
    agent._reset_stream_delivery_tracking()
    # Per-attempt first-chunk timestamp so a stale value never leaks into post_api_request.
    agent._last_api_first_chunk_at = agent._api_timing = None
    # api_messages was built for the primary; a fallback (DeepSeek / Kimi / MiMo) may
    # require reasoning_content — re-apply the echo-back pad (idempotent) and re-render
    # the prompt-cache decoration for the current provider.
    agent._reapply_reasoning_echo_for_provider(api_messages)
    api_messages, _moa_prepared_request, tools_for_api = (
        _redecorate_prompt_cache_for_provider(
            agent, api_messages, system_message=system_message, moa_prepared=_moa_prepared_request,
            tools_for_api=tools_for_api,
        )
    )
    # A model that rejected image content gets text only; history keeps the images.
    strip_images_for_rejecting_model(agent, api_messages)
    observe_request_tools(agent, tools_for_api)
    one_shot_cap = agent._ephemeral_max_output_tokens is not None  # the build consumes it
    api_kwargs = build_planned_kwargs(agent, api_messages, tools_for_api)
    if prefill:
        api_kwargs["extra_body"] = {
            **(api_kwargs.get("extra_body") or {}),
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
    if agent.api_mode == "codex_responses":
        from agent.codex_responses_adapter import drops_replay_item_ids

        api_kwargs = agent._get_transport().preflight_kwargs(
            api_kwargs, allow_stream=False, drop_replay_item_ids=drops_replay_item_ids(agent.base_url),
            sanitize_harmony_tokens=agent._is_codex_backend(),
        )
    # OpenRouter caching replays identical responses, even empty ones; an empty-response
    # retry must bypass the cache.
    if agent._empty_content_retries > 0 and agent._is_openrouter_url():
        _set_extra_header(api_kwargs, "X-OpenRouter-Cache", "false")
    _apply_user_turn_request_headers(agent, api_kwargs)
    planned_reserve = _output_reserve(agent, api_kwargs)
    from hermes_cli.middleware import RequestBlocked, SdkMiddlewareError, apply_llm_request_middleware
    try:
        _llm_request_mw = apply_llm_request_middleware(
            api_kwargs, task_id=effective_task_id, turn_id=turn_id, api_request_id=api_request_id,
            session_id=agent.session_id or "", platform=agent.platform or "", model=agent.model,
            provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode,
            api_call_count=api_call_count,
        )
        api_kwargs = _llm_request_mw.payload
        _original_api_kwargs = _llm_request_mw.original_payload
        _llm_middleware_trace = _llm_request_mw.trace
    except (RequestBlocked, SdkMiddlewareError):
        raise
    except Exception:
        logger.warning("LLM request middleware failed; sending the request unmodified", exc_info=True)
        _original_api_kwargs = dict(api_kwargs)
        _llm_middleware_trace = []
    if deferred_pressure is not None:
        if not one_shot_cap:  # middleware may lower the cap of this request only
            note_output_reserve(agent, max(planned_reserve, _output_reserve(agent, api_kwargs)))
        if _deferred_marker_active(agent) and not deferred_request_fits(agent, api_kwargs, deferred_pressure):
            raise RequestDeferred(agent.session_id)
    from agent.prompt_cache_clock import record_attempt_sent
    record_attempt_sent(agent, api_kwargs)
    return ApiRequestBuild(
        "fallthrough", api_messages, _moa_prepared_request, tools_for_api, api_kwargs,
        _original_api_kwargs, _llm_middleware_trace,
    )


def build_api_request(
    agent: Any, *, api_messages: Any, _moa_prepared_request: Any, tools_for_api: Any,
    system_message: Any, messages: Any, original_user_message: Any, approx_tokens: Any,
    total_chars: Any, retry_count: Any, api_call_count: Any, api_request_id: Any,
    api_start_time: Any, effective_task_id: Any, turn_id: Any, request_pressure_tokens: Any = None,
) -> ApiRequestBuild:
    """Assemble the attempt's request in the original order (every mutation happens BEFORE
    middleware/hooks/debug dumps observe the payload)."""
    from agent.conversation_loop import _moa_client_consumes_prepared_request

    # A retry can revisit the same projection after a rejection or a route change.
    prefill = has_open_fragment(messages) and bool(api_messages) and api_messages[-1].get("role") == "assistant"
    if prefill and not supports_open_length_continuation(agent):
        messages[-1]["_length_continuation_fragment"] = True
        api_messages = [*api_messages, append_continuation_nudge(messages)]
        prefill = False
    built = build_request_payload(
        agent, api_messages=api_messages, _moa_prepared_request=_moa_prepared_request,
        tools_for_api=tools_for_api, system_message=system_message, api_call_count=api_call_count,
        api_request_id=api_request_id, effective_task_id=effective_task_id, turn_id=turn_id,
        deferred_pressure=request_pressure_tokens or 0, prefill=prefill,
    )
    note_main_request(agent, built.api_kwargs, len(messages))
    # The request about to go out keeps its own prefix warm while its reply generates.
    start_in_flight_prompt_cache_warming(agent, built.api_kwargs)
    api_kwargs, api_messages, _moa_prepared_request = built.api_kwargs, built.api_messages, built._moa_prepared_request
    # Telemetry observes the built request, as before; the miss ledger observes in ``perform_api_call`` what
    # execution middleware actually sends, reusing these digests when that is this request untouched. Until
    # then no earlier attempt's facts stay in flight (a middleware short-circuit must not consume them).
    stage_cache_miss_request(agent, api_kwargs, observe_request_prefix(agent, api_kwargs))
    _fire_pre_api_request_hook(
        agent, api_kwargs, api_messages, built._llm_middleware_trace, messages=messages,
        original_user_message=original_user_message, approx_tokens=approx_tokens,
        total_chars=total_chars, retry_count=retry_count, api_call_count=api_call_count,
        api_request_id=api_request_id, api_start_time=api_start_time,
        effective_task_id=effective_task_id, turn_id=turn_id,
    )

    if env_var_enabled("HERMES_DUMP_REQUESTS"):
        agent._dump_api_request_debug(api_kwargs, reason="preflight")

    # Private to the in-process MoA facade; added after middleware/hooks/debug dumps so
    # none serializes it into the provider payload. Re-read the live client:
    # rotation/fallback/cleanup rebuild agent.client between attempts; a native OpenAI
    # client rejects this key (TypeError).
    if _moa_prepared_request is not None and agent.provider == "moa":
        if _moa_client_consumes_prepared_request(agent.client):
            api_kwargs["_moa_prepared_request"] = _moa_prepared_request
        else:
            logger.warning(
                "MoA client replaced mid-turn (client=%s); sending the "
                "prepared prompt without the MoA handshake",
                type(agent.client).__name__,
            )
    return built


def _deferred_marker_active(agent: Any) -> bool:
    """This session's deferral, and only while the compression that justified it still runs
    (or this retry cycle still owes its prepared-deferral wire fit check)."""
    from agent.compaction.persistence.locks import deferred_session

    marker = deferred_session.get()
    if marker is not None and marker.session_id == agent.session_id and marker.active():
        return True
    return has_deferred_prepared_guard(agent)


# Wire-body keys that carry input: Chat/Anthropic, Responses, Bedrock Converse.
_INPUT_KEYS = ("messages", "input", "instructions", "system", "tools", "toolConfig")


def _output_reserve(agent: Any, payload: dict[str, Any]) -> int:
    """Output tokens the provider sets aside for this request; 0 on an uncapped route."""
    overrides = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    caps = (agent._requested_output_cap_from_api_kwargs(part) for part in (sent_body(payload), overrides))
    return max((cap for cap in caps if cap is not None), default=0)


def projected_request_fits(agent: Any, messages: list[dict[str, Any]], active_system_prompt: str | None,
                           pressure: int, reserve: int) -> bool:
    """Price known inputs without consuming retry state, invoking request middleware or stamping history.

    Use a fresh transport: Responses and Converse remember the most recent request for decoding.
    Context selection, attachments and middleware can still change the final payload at dispatch.
    """
    from copy import deepcopy
    from agent.codex_persistent_turn import carried_updates, project_codex_persistent_turn, request_reasoning
    from agent.compaction.context_accounting import anchored_context_tokens
    from agent.compaction.host_views import usage_anchor
    from agent.reasoning_carriers import chat_wire_messages
    from agent.codex_responses_adapter import responses_wire_route
    from agent.transports import get_transport
    from agent.turn_context import effective_system_prompt, project_request_rows

    mode = agent.api_mode
    if mode not in ("chat_completions", "codex_responses", "anthropic_messages", "bedrock_converse"):
        return False
    try:
        transport = get_transport(mode)
        if transport is None:
            return False
        rows = project_request_rows(agent, messages)
        system = effective_system_prompt(agent, active_system_prompt)
        if system:
            rows.insert(0, {"role": "system", "content": system})
        offset = int(bool(rows and rows[0].get("role") == "system"))
        rows[offset:offset] = deepcopy(agent.prefill_messages or [])
        tools = request_tools(agent, agent.tools)
        overrides = agent.request_overrides or {}
        if mode == "chat_completions":
            profile, rows = chat_wire_messages(agent, rows)
            converted = transport.convert_messages(rows, model=agent.model, base_url=agent.base_url,
                                                   provider=agent.provider, provider_profile=profile)
            body = {"messages": converted, "tools": tools, **overrides}
        else:
            params: dict[str, Any] = {}
            set_aside = True  # only a Responses request of the chat's own turn carries Codex Persistent context
            if mode == "codex_responses":
                _, route = responses_wire_route(agent)
                reasoning, set_aside = request_reasoning(agent)
                params.update(route, base_url=agent.base_url, provider=agent.provider, request_overrides=overrides,
                              reasoning_config=reasoning)
            elif mode == "anthropic_messages":
                from agent.chat_completion_helpers import anthropic_wire_route
                params.update(anthropic_wire_route(agent))
            body = transport.build_kwargs(model=agent.model, messages=rows, tools=deepcopy(tools), **params)
            if not set_aside:
                anchored = anchored_context_tokens(messages, usage_anchor(agent)) is not None
                projected = project_codex_persistent_turn(
                    body, agent, measured=_pressure_is_measured(agent, pressure, anchored))
                return projected is not None and all(
                    deferred_input_fits(agent, sent, pressure, reserve, carried_updates(request.unmeasured,
                                                                                        sent.get("input")))
                    for request in projected for sent in (sent_body(request.body),))
        return deferred_input_fits(agent, sent_body(body), pressure, reserve)
    except Exception:
        logging.getLogger(__name__).debug("Cannot project request; compact inline", exc_info=True)
        return False


def _pressure_is_measured(agent: Any, pressure: int, anchored: bool) -> bool:
    """Whether ``pressure`` rests on the provider's usage (its anchor, or its last prompt count used as the floor)
    rather than on a rough count of the transcript, which turn start also shows as ``last_prompt_tokens``."""
    from agent.compaction.host_views import last_real_prompt_tokens

    return anchored or (pressure > 0 and pressure == last_real_prompt_tokens(agent.context_compressor))


def deferred_request_fits(agent: Any, payload: Any, pressure: int) -> bool:
    """Whether the request as sent fits the window: ``extra_body`` (where ``request_overrides``
    land) replaces same-named top-level keys on the wire, including ``messages``/``tools`` and the
    output cap. ``pressure``, plus the Codex Persistent updates it leaves out, is a floor under the wire
    estimate. Only this payload's own cap is reserved; an uncapped route reserves nothing, never a reservation
    recorded for an earlier route."""
    from agent.codex_persistent_turn import unmeasured_updates

    if not isinstance(payload, dict):
        return False
    body = sent_body(payload)
    anchored = agent._request_pressure_anchored is True  # agent_init default: False
    updates = unmeasured_updates(agent, body.get("input"), measured=_pressure_is_measured(agent, pressure, anchored))
    return deferred_input_fits(agent, body, pressure, _output_reserve(agent, payload), updates)


def deferred_input_fits(agent: Any, body: dict[str, Any], pressure: int, reserve: int,
                        unmeasured: Sequence[Any] = ()) -> bool:
    """Use the larger of the pressure with the ``unmeasured`` items it leaves out and the serialized inputs, both
    before scheduling and before send."""
    from agent.chat_completion_helpers import estimate_request_context_tokens
    from agent.compaction.persistence.locks import request_exceeds_model_window

    if type(pressure) is not int or pressure < 0:
        return False
    wire = estimate_request_context_tokens([body[key] for key in _INPUT_KEYS if key in body])
    return wire > 0 and request_exceeds_model_window(
        agent, max(pressure + estimate_request_context_tokens(list(unmeasured)), wire) + reserve
    ) is False


def refund_unsent_api_attempt(agent: Any, state: Any) -> None:
    """Undo one unsent iteration's API counter and budget charge (never a retry or grace call)."""
    if state.retry_count:
        return
    state.api_call_count = max(0, state.api_call_count - 1)
    agent._api_call_count = state.api_call_count
    if not state._iteration_budget_charged:
        return
    if agent.iteration_budget is not None:
        agent.iteration_budget.refund()
    state._iteration_budget_charged = False


def handle_refused_api_attempt(agent: Any, state: Any, exc: BaseException) -> dict[str, Any] | None:
    """Withhold the first blocked user prompt, refund the unsent attempt, and end the turn.
    A policy veto is a completed turn; a crashed plugin wrapper is a failed one; a deferred
    request is a soft ``compression_deferred`` turn."""
    from agent.conversation_loop import _compression_deferred_result, _turn_without_loop
    from hermes_cli.middleware import RequestBlocked, SdkMiddlewareError

    if isinstance(exc, RequestDeferred):
        refund_unsent_api_attempt(agent, state)
        agent._persist_session(state.messages, state.conversation_history)
        return _compression_deferred_result(agent, state.messages, state.api_call_count)
    if isinstance(exc, SdkMiddlewareError):
        state.failed = True

    if isinstance(exc, RequestBlocked) and state.api_call_count <= 1 and state.retry_count == 0:
        from agent.turn_context import _withhold_blocked_prompt

        index = state.current_turn_user_idx
        if 0 <= index < len(state.messages) and state.messages[index].get("role") == "user":
            _withhold_blocked_prompt(agent, state.messages[index], state.original_user_message)
    refund_unsent_api_attempt(agent, state)
    return _turn_without_loop(agent, state, str(exc))
