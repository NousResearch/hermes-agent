"""One provider completion for client-owned Responses tools.

The provider receives the caller's tools and replayed history. No AIAgent,
Hermes tool registry, or server-side tool execution participates in the turn.
"""

import asyncio
from contextlib import closing
from contextvars import copy_context

from agent.auxiliary_client import _CodexCompletionsAdapter, _create_openai_client
from agent.transports import get_transport
from gateway.platforms.api_server_runs import _submit_api_worker
from gateway.run import _resolve_gateway_model, _resolve_runtime_agent_kwargs
from hermes_cli.runtime_provider import _get_model_config
from hermes_cli.timeouts import get_provider_request_timeout
from gateway.platforms.client_responses._provider_stream import chat_stream, codex_stream


class _ClientFunctionCodexCompletions(_CodexCompletionsAdapter):
    """Keep the native Codex replay and collector, while honoring client choice."""

    def _build_responses_kwargs(self, kwargs):
        payload, model, timeout = super()._build_responses_kwargs(kwargs)
        tools = payload.get("tools", ())
        if len(tools) != len(kwargs.get("tools", ())) or any(
            tool["type"] != "function" for tool in tools
        ):
            raise ValueError("The configured provider cannot preserve client-owned function tools")
        if tools:
            choice = kwargs.get("tool_choice")
            if isinstance(choice, dict):
                name = choice["function"]["name"]
                aliases = {original: alias for alias, original in payload.get("_wire_aliases", {}).items()}
                choice = {"type": "function", "name": aliases.get(name, name)}
            if choice is not None:
                payload["tool_choice"] = choice
            if kwargs.get("parallel_tool_calls") is not None:
                payload["parallel_tool_calls"] = kwargs["parallel_tool_calls"]
        return payload, model, timeout


def _resolve_runtime(adapter, route, overrides):
    # An explicitly selected provider can work even if the default credential is unavailable.
    selected = overrides.get("requested_provider") or (route or {}).get("provider")
    runtime = (
        {"provider": _get_model_config().get("provider")}
        if selected else dict(_resolve_runtime_agent_kwargs())
    )
    model = runtime.pop("model", None) or _resolve_gateway_model()
    model, _, _, _ = adapter._select_agent_runtime(
        runtime, model, requested_model=overrides.get("requested_model"),
        requested_provider=overrides.get("requested_provider"), route=route,
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None,
        session_id=None, require_selected_provider=bool(selected),
    )
    if runtime.get("api_mode") not in (None, "chat_completions", "codex_responses"):
        raise ValueError("Client function tools require a Chat Completions or Codex Responses provider")
    return model, runtime


def _normalize(response, declared_names):
    transport = get_transport("chat_completions")
    # No Chat aliases were emitted; the Codex adapter already removes its own.
    transport._last_wire_aliases = {}
    if not transport.validate_response(response):
        raise ValueError("The provider returned no model completion")
    outcome = transport.normalize_response(response)
    if outcome.finish_reason in ("length", "incomplete"):
        raise ValueError("The provider did not complete the response")
    calls = []
    call_ids = set()
    for call in outcome.tool_calls or ():
        if (
            not isinstance(call.id, str) or not 1 <= len(call.id) <= 64
            or call.id.strip() != call.id or call.id in call_ids
            or call.name not in declared_names or not isinstance(call.arguments, str)
        ):
            raise ValueError("The provider returned an invalid client function call")
        call_ids.add(call.id)
        calls.append({"id": call.id, "name": call.name, "arguments": call.arguments})
    if not calls and not outcome.content:
        raise ValueError("The provider returned neither text nor a client function call")
    usage = outcome.usage
    return {
        "text": outcome.content,
        "tool_calls": calls,
        "usage": {
            "input_tokens": usage.prompt_tokens if usage else 0,
            "output_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        },
    }


def _complete(adapter, client_input, route, overrides, emit=None):
    model, runtime = _resolve_runtime(adapter, route, overrides)
    request = {"model": model, "messages": client_input.messages, "stream": False}
    timeout = get_provider_request_timeout(runtime.get("provider") or "", model)
    if timeout is not None:
        request["timeout"] = timeout
    if client_input.tools:
        request["tools"] = client_input.tools
        if client_input.tool_choice is not None:
            request["tool_choice"] = client_input.tool_choice
        if client_input.parallel_tool_calls is not None:
            request["parallel_tool_calls"] = client_input.parallel_tool_calls
    credentials = {key: runtime.get(key) for key in ("api_key", "base_url")}
    if not all(credentials.values()):
        raise ValueError("The configured provider has no resolved credentials or endpoint")
    with closing(_create_openai_client(**credentials)) as client:
        completion = (
            _ClientFunctionCodexCompletions(client, model)
            if runtime.get("api_mode") == "codex_responses" else client.chat.completions
        )
        if emit is None:
            response = completion.create(**request)
        elif runtime.get("api_mode") == "codex_responses":
            response = codex_stream(completion, request, emit)
        else:
            response = chat_stream(client, request, emit)
    return _normalize(response, {tool["function"]["name"] for tool in client_input.tools})


async def infer(adapter, client_input, *, route, overrides):
    """Collect one complete provider result for a JSON response."""
    def run():
        return _complete(adapter, client_input, route, overrides)

    context = copy_context()
    return await _submit_api_worker(asyncio.get_running_loop(), lambda: context.run(run))


async def infer_stream(adapter, client_input, *, route, overrides, emit):
    """Forward provider deltas from the worker thread while collecting the final result."""
    context = copy_context()
    return await _submit_api_worker(
        asyncio.get_running_loop(),
        lambda: context.run(_complete, adapter, client_input, route, overrides, emit),
    )
