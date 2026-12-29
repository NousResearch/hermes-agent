"""One answer-only request after the live reasoning repetition guard cuts an eligible stream.

Keep the original chat request, not a reconstructed transcript or a new user turn. The
initial supported route is local Inkling 2: TensorFold and llama-server expose the
stateless apply-template endpoint, which can prove that a lower effort is actually
honored (a generic OpenAI-compatible endpoint may simply ignore the field).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import logging
import re
import sys
import time
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_TRACEPARENT = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


def _request_identity(request: dict) -> dict:
    """Copy a request, masking only the per-attempt W3C trace span inside ``extra_headers``.

    Managed Relay stamps a fresh ``traceparent`` (new span id, same trace id) on each
    physical attempt of one logical call. That carrier is transport metadata, not request
    identity: keep the version, trace id and flags exact and mask only the span id. Every
    other field, including every other header, stays exact for the equality check."""
    body = deepcopy(request)
    headers = body.get("extra_headers")
    if not isinstance(headers, dict):
        return body
    for key, value in list(headers.items()):
        if str(key).lower() != "traceparent" or not isinstance(value, str):
            continue
        match = _TRACEPARENT.match(value.strip())
        if match:
            headers[key] = f"{match.group(1)}-{match.group(2)}-{'0' * 16}-{match.group(4)}"
    return body


def _mark_recovery_usage_booked(response) -> None:
    try:
        response._recovery_usage_booked = True
    except Exception:
        logger.debug("Could not mark a repetition response as usage-booked", exc_info=True)


def _book_discarded_response(agent, state, response) -> None:
    """Book a received response whose output is discarded: ledger only, once, never context."""
    if response is None or getattr(response, "_recovery_usage_booked", False):
        return
    from agent.turn_usage import record_response_usage

    started = getattr(state, "api_start_time", None)
    record_response_usage(
        agent, response, messages=state.messages,
        api_call_count=state.api_call_count,
        api_duration=max(0.0, time.time() - float(started)) if started else 0.0,
        compression_attempts=getattr(state, "compression_attempts", 0),
        max_compression_attempts=getattr(state, "max_compression_attempts", 0),
        accepted=False,
    )
    _mark_recovery_usage_booked(response)



class RepetitionRetryBlocked(Exception):
    """Recovery could not safely submit its one inference request."""


def is_candidate(route: tuple, model: Any) -> bool:
    from agent.process_transport import is_local_server

    _, provider, base_url, mode = route
    return (
        mode == "chat_completions"
        and isinstance(model, str)
        and model.lower() in {"inkling-2-mini", "inkling-2-small"}
        and urlsplit(base_url).scheme in {"http", "https"}
        and is_local_server(base_url, provider)
    )


def _tool_batches(rows, *, recorded: bool) -> tuple[Any, str | None]:
    """An unambiguous suffix is user → zero or more complete assistant/tool batches."""
    from session_rules.tool_outcomes import is_interrupted_tool_result
    from tools.results import tool_may_have_side_effect

    mismatch = "The original turn checkpoint could not be verified."
    if not rows or rows[0].get("role") not in {"user", "developer"}:
        return None, mismatch
    batches, seen, pending = [], set(), {}
    for row in rows[1:]:
        role = row.get("role")
        if role == "assistant" and not pending and isinstance(row.get("tool_calls"), list) and row["tool_calls"]:
            calls = []
            for call in row["tool_calls"]:
                call_id, function = call.get("id"), call.get("function") or {}
                name, arguments = function.get("name"), function.get("arguments")
                if recorded and tool_may_have_side_effect(name or ""):
                    return None, "A prior tool may have changed state; reconcile its result before retrying."
                if not call_id or call_id in seen or not name or not isinstance(arguments, str):
                    return None, mismatch
                seen.add(call_id)
                pending[call_id] = name
                calls.append((call_id, name, json.dumps(json.loads(arguments), sort_keys=True)))
            batches.append((calls, {}))
        elif role == "tool" and row.get("tool_call_id") in pending:
            call_id = row["tool_call_id"]
            content = row.get("content")
            if recorded and (row.get("effect_disposition") not in (None, "none")
                             or is_interrupted_tool_result(content)):
                return None, "A prior tool result is uncertain or interrupted; reconcile it before retrying."
            if not content:
                return None, mismatch
            pending.pop(call_id)
            batches[-1][1][call_id] = content
        else:
            return None, mismatch
    return (batches, None) if not pending else (None, mismatch)


def checkpoint_problem(messages, user_idx, kwargs, *, durable: bool = False) -> str | None:
    from persistence.conversation.messages import DB_PERSISTED_MARKER_KEY

    mismatch = "The original turn checkpoint could not be verified."
    wire = kwargs.get("messages")
    if not isinstance(user_idx, int) or not 0 <= user_idx < len(messages) or not isinstance(wire, list):
        return mismatch
    if messages[user_idx].get("role") != "user":
        return mismatch
    try:
        rows = messages[user_idx:]
        recorded, problem = _tool_batches(rows, recorded=True)
        if problem:
            return problem
        if durable and any(row.get(DB_PERSISTED_MARKER_KEY) is not True for row in rows[1:]):
            return "The completed tool rows were not verified as committed."
        wire_idx = next(i for i in range(len(wire) - 1, -1, -1) if wire[i].get("role") == "user")
        if wire[wire_idx].get("content") != messages[user_idx].get("content"):
            return mismatch
        sent, problem = _tool_batches(wire[wire_idx:], recorded=False)
        if problem or sent != recorded:
            return mismatch
    except (AttributeError, StopIteration, TypeError, ValueError):
        return mismatch
    return None


def recovery_stop_reason(agent) -> str | None:
    """Check the same turn's authority both at admission and just before the socket opens."""
    if agent._interrupt_requested or agent._has_pending_redirect() or agent._turn_user_intervened:
        return "The turn was stopped or redirected."
    if sys.is_finalizing():
        return "The process is shutting down."
    from gateway.drain_control import drain_requested

    runner_ref = getattr(sys.modules.get("gateway.run"), "_gateway_runner_ref", None)
    runner = runner_ref() if callable(runner_ref) else None
    if (drain_requested() or getattr(runner, "_draining", False)
            or getattr(runner, "_external_drain_active", False)):
        return "The gateway is draining."
    if getattr(agent, "_incremental_persistence_failed", False):
        return "The turn could not commit its tool results."
    budget = getattr(agent, "run_budget_seconds", None)
    started = getattr(agent, "_run_budget_started_at", None)
    if budget and started and time.time() >= started + budget:
        return "The turn's time budget is exhausted."
    db = getattr(agent, "_session_db", None)
    if db is not None and agent.session_id and not getattr(agent, "_persist_disabled", False):
        from agent.agent_init_session import agent_interface

        holder = getattr(agent, "_active_session_turn_lease_holder", None)
        try:
            store = agent_interface(agent)
            expiry = store.coordination.turn_lease_expires_at(session_id=agent.session_id, holder=holder) if holder and store else None
        except Exception:
            logger.debug("Could not verify the lease for repetition recovery", exc_info=True)
            expiry = None
        if not isinstance(expiry, (float, int)) or not expiry > time.time():
            return "The turn no longer has a verified session lease."
    return None


@dataclass(frozen=True)
class RepetitionCheckpoint:
    route: tuple
    base_url: str
    client_headers_digest: bytes = field(repr=False)
    request: dict = field(repr=False)


def _client_headers_digest(client) -> bytes:
    return hashlib.sha256(repr(sorted(_client_headers(client).items())).encode()).digest()


def _client_headers(client) -> dict[str, str]:
    headers = {}
    if client.api_key:
        headers["authorization"] = f"Bearer {client.api_key}"
    # OpenAI uses Omit sentinels for absent headers; their object identities are not wire values.
    headers.update((k.lower(), v) for k, v in client.default_headers.items() if isinstance(v, str))
    return headers


def capture_checkpoint(route: tuple, client, kwargs: dict) -> RepetitionCheckpoint | None:
    """Capture the chat request after middleware/Relay and immediately before SDK serialization."""
    if not is_candidate(route, kwargs.get("model")):
        return None
    from openai import OpenAI

    if type(client) is not OpenAI or client.max_retries != 0 or client._client.follow_redirects:
        return None
    parsed = urlsplit(str(client.base_url))
    if (parsed.scheme not in {"http", "https"} or parsed.username or parsed.password
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") not in {"", "/v1"}):
        return None
    from agent.model_metadata import is_local_endpoint

    if not is_local_endpoint(str(client.base_url)):
        return None
    extra = kwargs.get("extra_body") or {}
    if not isinstance(extra, dict) or extra.keys() & {"messages", "model", "tools", "stream", "provider", "plugins"}:
        return None  # SDK extra_body cannot be allowed to override the checkpoint or select a new route.
    if kwargs.get("tool_choice") not in (None, "auto", "none") or extra.get("tool_choice") not in (None, "auto", "none"):
        return None  # The original request explicitly required a tool; answer-only recovery cannot fulfill it.
    return RepetitionCheckpoint(route, str(client.base_url), _client_headers_digest(client), deepcopy({
        k: v for k, v in kwargs.items() if k not in {"stream", "timeout"}
    }))


@dataclass
class RepetitionRetry:
    checkpoint: RepetitionCheckpoint
    # The transport sets this immediately before the one SDK create, not on a render probe.
    effort_sent: str | None = None


def _rendered_effort(client, endpoint: str, body: dict, headers: Any) -> float | None:
    reply = client._client.post(endpoint, json=body, headers=headers, timeout=2.0, follow_redirects=False)
    reply.raise_for_status()
    prompt = reply.json().get("prompt")
    if not isinstance(prompt, str):
        return None
    match = re.match(r"<\|message_system\|><\|content_text\|>Thinking effort level: (0(?:\.\d+)?|1)<\|end_message\|>", prompt)
    return float(match[1]) if match else None


def lower_effort_request(agent, retry: RepetitionRetry, client, kwargs: dict, route: tuple) -> dict:
    """Prove the actual lower knob on a fixed synthetic prompt, never the user's transcript.

    This runs on the request worker with the already selected HTTP client so the probes
    inherit its exact destination, auth and TLS. They don't invoke the model.
    """
    checkpoint = retry.checkpoint
    comparable = {k: v for k, v in kwargs.items() if k not in {"stream", "timeout"}}
    if (route != checkpoint.route or str(getattr(client, "base_url", "")) != checkpoint.base_url
            or getattr(getattr(client, "_client", None), "follow_redirects", None) is not False
            or getattr(client, "max_retries", None) != 0 or retry.effort_sent is not None
            or _client_headers_digest(client) != checkpoint.client_headers_digest
            or _request_identity(comparable) != _request_identity(checkpoint.request)):
        raise RepetitionRetryBlocked("The original request or route changed before it could be retried.")
    payload = deepcopy(kwargs)
    extra = payload.get("extra_body") or {}
    body = {**payload, **extra}
    if isinstance(agent.reasoning_config, dict) and agent.reasoning_config.get("enabled") is False:
        raise RepetitionRetryBlocked("Reasoning was explicitly disabled for this turn; recovery was not sent.")
    probe = {key: body[key] for key in ("model", "reasoning_effort", "thinking", "enable_thinking") if key in body}
    template = body.get("chat_template_kwargs")
    if template is not None:
        if not isinstance(template, dict) or template.keys() - {"reasoning_effort", "thinking", "enable_thinking", "clear_thinking"}:
            raise RepetitionRetryBlocked("The route's template controls could not be verified.")
        probe["chat_template_kwargs"] = template
    probe["messages"] = [{"role": "user", "content": "Template capability check."}]
    endpoint = checkpoint.base_url.rstrip("/").removesuffix("/v1") + "/apply-template"
    headers = {**_client_headers(client), **{k.lower(): v for k, v in (payload.get("extra_headers") or {}).items()}}
    for key in tuple(headers):
        if key.lower() in {"host", "content-length", "transfer-encoding"}:
            raise RepetitionRetryBlocked("The route uses custom HTTP framing; recovery was not sent.")

    def ensure_authority():
        if agent._interrupt_requested:
            raise InterruptedError("Agent interrupted before repetition recovery")
        live = tuple(str(getattr(agent, attr, "") or "") for attr in ("model", "provider", "base_url", "api_mode"))
        if live != checkpoint.route:
            raise RepetitionRetryBlocked("The route changed before repetition recovery.")
        if problem := recovery_stop_reason(agent):
            raise RepetitionRetryBlocked(problem)

    try:
        ensure_authority()
        original = _rendered_effort(client, endpoint, probe, headers)
        if original is None or original <= 0.1:
            raise RepetitionRetryBlocked("The route did not verify a lower enabled reasoning effort.")
        effort = "low" if original > 0.2 else "minimal"
        ensure_authority()
        lowered = _rendered_effort(client, endpoint, {**probe, "reasoning_effort": effort}, headers)
        if lowered is None or not 0 < lowered < original:
            raise RepetitionRetryBlocked("The route did not verify a lower enabled reasoning effort.")
    except (InterruptedError, RepetitionRetryBlocked):
        raise
    except Exception as exc:
        logger.debug("Repetition recovery capability check failed (%s)", type(exc).__name__, exc_info=True)
        raise RepetitionRetryBlocked("The route's lower reasoning effort could not be verified.") from None
    ensure_authority()
    # ``extra_body`` is merged into the JSON request by the SDK and wins any duplicate top-level
    # field. Keep every message/tool result and every other setting exactly as first sent.
    payload["extra_body"] = {**extra, "reasoning_effort": effort}
    if body.get("tools"):
        payload["extra_body"]["tool_choice"] = "none"
    retry.effort_sent = effort
    logger.info("Retrying a reasoning repetition cut once on the same route (effort=%s)", effort)
    return payload


def end_repetition_recovery(agent, state, detail: str) -> dict[str, Any]:
    from agent.stream_delivery import settle_repetition_recovery_stream
    from agent.turn_failure_copy import stamp_failure
    from agent.turn_truncation import partial_result

    settle_repetition_recovery_stream(agent, final_text="", error=detail)
    summary = f"⚠️ **Response Stopped — Repetition Detected**\n\n{detail}"
    agent._cleanup_task_resources(state.effective_task_id)
    agent._persist_session(state.messages, state.conversation_history)
    return stamp_failure(partial_result(state.messages, state.api_call_count, summary, detail, failed=True),
                         "truncated", False)


def _recovered_reply_problem(agent, state) -> str | None:
    from agent.turn_recovery import validate_response_shape
    from agent.turn_response_check import _derive_finish_reason
    from agent.turn_truncation import normalize_response_for_agent

    response = state.response
    if getattr(response, "_runaway_repetition", None) is True:
        return "The one lower-effort retry also entered a repetition loop. No further retry was made."
    if (not state.repetition_retry.effort_sent
            or getattr(response, "_repetition_recovery_buffered", None) is not True
            or validate_response_shape(agent, response)[0]):
        return "The recovery did not return a valid provider response. No further retry was made."
    reply = normalize_response_for_agent(agent, response)
    reason, _blank_stop = _derive_finish_reason(agent, response, state.messages)
    if reply.tool_calls or reason == "tool_calls":
        return "The lower-effort retry requested tool work. No tools were run by the retry."
    if reason != "stop" or not agent._has_content_after_think_block(reply.content or ""):
        return "The lower-effort retry did not produce a complete answer. No further retry was made."
    return None


def recover_reasoning_cut(agent, state) -> dict[str, Any] | None:
    """The guard cut before an answer. Use its exact checkpoint for at most one inference."""
    from agent import relay_llm
    from agent.conversation_loop import _review_input_budget_exhausted, _run_phase
    from agent.prompt_cache_lifecycle import cancel_prompt_cache_warming
    from agent.stream_delivery import settle_repetition_recovery_stream
    from agent.turn_api_call import handle_api_interrupt, perform_api_call, stop_thinking_spinner
    from agent.turn_response_check import check_api_response

    cut = state.response
    agent._repetition_recovery_end_pending = False
    # Book the discarded guard-cut response before any recovery-admission decision, exactly
    # like the ordinary response-check path books a length/refused reply (ledger only).
    _book_discarded_response(agent, state, cut)
    route = {"model_name": agent.model, "provider_name": agent.provider}
    relay_llm.complete_logical_call(state.api_request_id, outcome="failed", error_class="repetition_guard", **route)
    state.thinking_spinner = stop_thinking_spinner(agent, state.thinking_spinner)
    if agent._interrupt_requested:
        _run_phase(handle_api_interrupt, agent, state)
        return None
    if problem := recovery_stop_reason(agent):
        return end_repetition_recovery(agent, state, problem)
    if cut._runaway_partial_output or state.truncated_response_parts or state.length_continue_retries:
        return end_repetition_recovery(agent, state,
            "The interrupted attempt already started an answer or tool call. It is incomplete and was not restarted.")
    checkpoint = cut._runaway_repetition_checkpoint
    durable = getattr(agent, "_session_db", None) is not None and not getattr(agent, "_persist_disabled", False)
    if problem := checkpoint_problem(state.messages, state.current_turn_user_idx, checkpoint.request, durable=durable):
        return end_repetition_recovery(agent, state, problem)
    if (state.api_call_count >= agent.max_iterations or _review_input_budget_exhausted(agent)
            or not agent.iteration_budget.consume()):
        return end_repetition_recovery(agent, state, "No turn budget remained for a lower-effort retry.")

    state.repetition_recovery_used = True
    state.repetition_retry = RepetitionRetry(checkpoint)
    state.api_call_count += 1
    agent._api_call_count = state.api_call_count
    state.api_request_id = agent._current_api_request_id = f"{state.turn_id}:api:{state.api_call_count}"
    state.api_start_time = time.time()
    state.api_kwargs = deepcopy(checkpoint.request)
    state._original_api_kwargs = deepcopy(checkpoint.request)
    cancel_prompt_cache_warming(agent, "repetition guard cut")
    agent._reset_stream_delivery_tracking()
    agent._last_api_first_chunk_at = None
    try:
        if _run_phase(perform_api_call, agent, state).action == "break":
            relay_llm.complete_logical_call(state.api_request_id, outcome="cancelled", **route)
            settle_repetition_recovery_stream(
                agent, final_text="", error="The turn was redirected before the recovered answer was accepted.")
            return None  # existing interruption/redirect handling applies the newer input
        if agent._interrupt_requested:
            raise InterruptedError
        detail = recovery_stop_reason(agent) or _recovered_reply_problem(agent, state)
        if detail is None:
            _run_phase(check_api_response, agent, state)
            return None  # normal response intake, output transforms, stop gates, and finalization
        _book_discarded_response(agent, state, state.response)
    except InterruptedError:
        relay_llm.complete_logical_call(state.api_request_id, outcome="cancelled", **route)
        _book_discarded_response(agent, state, state.response)
        _run_phase(handle_api_interrupt, agent, state)
        settle_repetition_recovery_stream(
            agent, final_text="", error="The turn was interrupted before the recovered answer was accepted.")
        if not state._retry.restart_with_redirected_messages:
            _refund_unsent(agent, state)
        return None
    except RepetitionRetryBlocked as exc:
        _book_discarded_response(agent, state, state.response)
        detail = str(exc)
    except Exception as exc:
        _book_discarded_response(agent, state, state.response)
        status = getattr(exc, "status_code", None)
        cause = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
        logger.debug("Repetition recovery failed (%s)", cause, exc_info=True)
        detail = f"The lower-effort recovery failed ({cause}). No further retry was made."

    relay_llm.complete_logical_call(state.api_request_id, outcome="failed", error_class="repetition_recovery", **route)
    _refund_unsent(agent, state)
    return end_repetition_recovery(agent, state, detail)


def _refund_unsent(agent, state) -> None:
    if state.repetition_retry.effort_sent is None:
        # An unsupported route never opened the inference request.
        state.api_call_count -= 1
        agent._api_call_count = state.api_call_count
        agent.iteration_budget.refund()
