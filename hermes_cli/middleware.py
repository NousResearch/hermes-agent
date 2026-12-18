"""Hermes middleware contract helpers.

Observer hooks report what happened. Middleware can change what happens by rewriting a request or
wrapping the actual execution callback. Agent-loop call sites and plugins share this vocabulary.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)

OBSERVER_SCHEMA_VERSION = "hermes.observer.v1"
MIDDLEWARE_SCHEMA_VERSION = "hermes.middleware.v1"

TOOL_REQUEST_MIDDLEWARE = "tool_request"
TOOL_EXECUTION_MIDDLEWARE = "tool_execution"
LLM_REQUEST_MIDDLEWARE = "llm_request"
LLM_EXECUTION_MIDDLEWARE = "llm_execution"

VALID_MIDDLEWARE: set[str] = {
    TOOL_REQUEST_MIDDLEWARE, TOOL_EXECUTION_MIDDLEWARE, LLM_REQUEST_MIDDLEWARE, LLM_EXECUTION_MIDDLEWARE,
}


@dataclass
class RequestMiddlewareResult:
    """Result of applying request middleware to a mutable payload."""

    payload: Any
    original_payload: Any
    changed: bool = False
    trace: list[dict[str, Any]] = field(default_factory=list)


def observer_payload(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("telemetry_schema_version", OBSERVER_SCHEMA_VERSION)
    return kwargs


def middleware_payload(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("telemetry_schema_version", OBSERVER_SCHEMA_VERSION)
    kwargs.setdefault("middleware_schema_version", MIDDLEWARE_SCHEMA_VERSION)
    return kwargs


def _safe_copy(payload: Any) -> Any:
    """Deep-copy a request payload, tolerating non-deepcopyable members.

    An LLM request can carry clients/callbacks/file handles; a hard ``deepcopy`` failure would
    otherwise abort the whole request-middleware pass.
    """
    try:
        return deepcopy(payload)
    except Exception as exc:  # pragma: no cover - exercised via fallback test
        logger.debug("deepcopy failed for request payload (%s); using shallow copy", exc)
        return dict(payload) if isinstance(payload, dict) else payload


def _apply_request_chain(
    kind: str, payload_key: str, trace: list[dict[str, Any]], original: Any, **kwargs: Any
) -> RequestMiddlewareResult:
    """Feed ``kwargs[payload_key]`` through every ``kind`` middleware; each may return ``{payload_key: {...}}``."""
    from hermes_cli.plugins import invoke_middleware

    current = kwargs[payload_key]
    for result in invoke_middleware(kind, _payload_key=payload_key, **middleware_payload(**kwargs)):
        if not isinstance(result, dict):
            continue
        next_payload = result.get(payload_key)
        if not isinstance(next_payload, dict):
            continue
        current = _safe_copy(next_payload)
        entry = {
            key: value
            for key in ("source", "reason", "name")
            if isinstance(value := result.get(key), str) and value
        }
        trace.append(entry or {"source": "plugin"})
    return RequestMiddlewareResult(
        payload=current, original_payload=original, changed=bool(trace), trace=trace,
    )


def apply_llm_request_middleware(request: dict[str, Any], **context: Any) -> RequestMiddlewareResult:
    """Apply registered LLM request middleware; ``{"request": {...}}`` replaces the provider kwargs."""
    from hermes_cli.plugins import has_middleware

    if not has_middleware(LLM_REQUEST_MIDDLEWARE):
        return RequestMiddlewareResult(payload=request, original_payload=request)

    original_request = _safe_copy(request)
    return _apply_request_chain(
        LLM_REQUEST_MIDDLEWARE, "request", [], original_request,
        request=_safe_copy(original_request), original_request=original_request, **context,
    )


def apply_tool_request_middleware(
    tool_name: str, args: dict[str, Any], *, original_args: dict[str, Any] | None = None, **context: Any
) -> RequestMiddlewareResult:
    """Apply registered tool request middleware; ``{"args": {...}}`` replaces the effective tool
    arguments before hooks, guardrails, approvals, and execution see them. ``original_args`` is the
    model's pre-Relay call when ``args`` already carries Relay rewrites (defaults to ``args``)."""
    original_args = _safe_copy(args if original_args is None else original_args)
    current_args = _safe_copy(args)
    trace: list[dict[str, Any]] = []

    session_id = str(context.get("session_id") or "")
    skip_relay = bool(context.pop("skip_relay", False))
    if session_id and not skip_relay:
        from agent import relay_runtime

        relay_args = relay_runtime.apply_tool_request_intercepts(
            session_id=session_id, tool_name=tool_name, args=current_args)
        if relay_args != current_args:
            current_args = _safe_copy(relay_args)
            trace.append({"source": "nemo_relay"})

    from hermes_cli.plugins import has_middleware

    if not has_middleware(TOOL_REQUEST_MIDDLEWARE):
        return RequestMiddlewareResult(
            payload=args if not trace else current_args, original_payload=args,
            changed=bool(trace), trace=trace,
        )
    return _apply_request_chain(
        TOOL_REQUEST_MIDDLEWARE, "args", trace, original_args,
        tool_name=tool_name, args=current_args, original_args=original_args, **context,
    )


MODEL_CALL_POLICY_HOOK = "pre_model_call_policy"
_DEFAULT_MODEL_CALL_BLOCK_MESSAGE = "Model request blocked by policy."


class ModelCallBlocked(BaseException):
    """A ``pre_model_call_policy`` block: this provider attempt was never sent.

    ``BaseException`` on purpose: provider retry, credential rotation and fallback handlers catch
    ``Exception``, and a policy denial must never be retried on another route. The turn loop ends
    the turn with it; public auxiliary entry points re-raise it as :class:`ModelCallDenied`."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ModelCallDenied(RuntimeError):
    """What an auxiliary caller (``call_llm``) sees when a policy blocked its request."""


def _model_call_policy_payload(request: Any, **context: Any) -> dict[str, Any]:
    """Minimal attempt metadata: identity, route and request shape. No message content, no
    credentials, no full URL; the request itself is never handed over, so nothing can mutate it."""
    from urllib.parse import urlsplit

    request = request if isinstance(request, dict) else {}
    messages = request.get("messages")
    if not isinstance(messages, list):
        messages = request.get("input")
    if not isinstance(messages, list):
        messages = []
    last = messages[-1] if messages else None
    try:
        host = urlsplit(str(context.pop("base_url", "") or "")).hostname or ""
    except ValueError:
        host = ""
    payload = {
        "call_kind": "conversation", "aux_task": "", "session_id": "", "parent_session_id": "",
        "task_id": "", "turn_id": "", "api_request_id": "", "retry_count": 0, "platform": "",
        "provider": "", "api_mode": "",
    }
    payload.update({k: v for k, v in context.items() if v is not None})
    payload.update(
        model=str(request.get("model") or context.get("model") or ""), base_url_host=host,
        message_count=len(messages), tool_count=len(request.get("tools") or []),
        last_message_role=str(last.get("role") or "") if isinstance(last, dict) else "",
    )
    return payload


def gate_model_call(request: Any, **context: Any) -> None:
    """Ask ``pre_model_call_policy`` plugins about ONE provider attempt; raise
    :class:`ModelCallBlocked` on the first ``{"action": "block", "message": ...}``.

    No registered callback = no work and no behaviour change. A callback that raises or times out
    blocks (the dispatcher's fail-closed set); so does a dispatcher failure."""
    from hermes_cli import lifecycle

    try:
        if not lifecycle.has_hook(MODEL_CALL_POLICY_HOOK):
            return
    except Exception:
        logger.warning("Unable to inspect %s; sending the request", MODEL_CALL_POLICY_HOOK, exc_info=True)
        return
    try:
        results = lifecycle.invoke_hook(MODEL_CALL_POLICY_HOOK, **_model_call_policy_payload(request, **context))
    except Exception as exc:
        logger.warning("%s dispatch failed; blocking the request", MODEL_CALL_POLICY_HOOK, exc_info=True)
        raise ModelCallBlocked(f"{MODEL_CALL_POLICY_HOOK} could not be evaluated: {type(exc).__name__}") from None
    for result in results:
        if isinstance(result, dict) and result.get("action") == "block":
            message = result.get("message")
            message = message.strip()[:500] if isinstance(message, str) else ""
            raise ModelCallBlocked(message or _DEFAULT_MODEL_CALL_BLOCK_MESSAGE)


MODEL_SWITCH_POLICY_HOOK = "pre_model_switch_policy"


def model_switch_veto(*, source: str, from_provider: str = "", from_model: str = "", to_provider: str = "",
                      to_model: str = "", to_base_url: str = "", is_global: bool = False, reason: str = "") -> str | None:
    """Ask ``pre_model_switch_policy`` plugins about ONE model switch before anything changes.

    Returns ``None`` to allow, else the refusal sentence the caller shows instead of switching.
    No registered callback = no work. Fails closed like ``gate_model_call``: a raising or timed-out
    policy (``plugins.hook_callback_timeout``) or a dispatcher failure refuses the switch, and the
    sentence names the hook and the setting to change."""
    from urllib.parse import urlsplit

    from hermes_cli import lifecycle

    try:
        if not lifecycle.has_hook(MODEL_SWITCH_POLICY_HOOK):
            return None
    except Exception:
        logger.warning("Unable to inspect %s; allowing the switch", MODEL_SWITCH_POLICY_HOOK, exc_info=True)
        return None
    try:
        host = urlsplit(str(to_base_url or "")).hostname or ""
    except ValueError:
        host = ""
    target = f"{to_model} via {to_provider}" if to_provider else to_model
    try:
        results = lifecycle.invoke_hook(
            MODEL_SWITCH_POLICY_HOOK, source=source, from_provider=from_provider, from_model=from_model,
            to_provider=to_provider, to_model=to_model, to_base_url_host=host, is_global=bool(is_global),
            reason=reason)
    except Exception as exc:
        logger.warning("%s dispatch failed; refusing the switch", MODEL_SWITCH_POLICY_HOOK, exc_info=True)
        results = [{"action": "block", "message": f"{MODEL_SWITCH_POLICY_HOOK} could not be evaluated ({type(exc).__name__})"}]
    for result in results:
        if isinstance(result, dict) and result.get("action") == "block":
            message = result.get("message")
            message = message.strip()[:500] if isinstance(message, str) else ""
            refusal = f"Model switch to {target} refused by policy: {message or 'no reason given'}"
            logger.warning("%s (source=%s, from=%s/%s)", refusal, source, from_provider, from_model)
            return refusal
    return None


def model_switch_policy_step(source: str) -> Callable[[Any], Any]:
    """The ``switch_model`` pipeline step (after routing, before credentials, any network probe
    or any caller's state change): a refusal becomes the switch's failure result."""
    def step(st: Any) -> Any:
        refusal = model_switch_veto(
            source=source or "model_switch", from_provider=st.current_provider, from_model=st.current_model,
            to_provider=st.target_provider, to_model=st.new_model, is_global=st.is_global)
        return st.fail(refusal) if refusal else None
    return step


def run_llm_execution_middleware(
    request: dict[str, Any], next_call: Callable[[dict[str, Any]], Any], **context: Any) -> Any:
    """Run provider execution through registered LLM execution middleware."""
    return _run_execution_chain(
        LLM_EXECUTION_MIDDLEWARE, next_call,
        request=request, original_request=context.pop("original_request", request), **context)


def run_tool_execution_middleware(
    tool_name: str, args: dict[str, Any], next_call: Callable[[dict[str, Any]], Any], **context: Any,
) -> Any:
    """Run tool execution through registered tool execution middleware."""
    return _run_execution_chain(
        TOOL_EXECUTION_MIDDLEWARE, next_call,
        tool_name=tool_name, args=args, original_args=context.pop("original_args", args), **context)


class _DownstreamExecutionError(Exception):
    """Marks an exception raised BELOW a middleware frame so the frame's own failure handling
    (skip-and-continue) doesn't swallow it."""

    def __init__(self, original: BaseException) -> None:
        super().__init__(str(original))
        self.original = original


def _run_execution_chain(kind: str, terminal_call: Callable[[Any], Any], **kwargs: Any) -> Any:
    from hermes_cli.plugins import _delivery_manager
    from hermes_cli.plugins_dispatch import PluginDispatchMixin

    payload_key = "request" if "request" in kwargs else "args"
    manager = _delivery_manager()
    callbacks = list(manager._middleware.get(kind, []))
    if not callbacks:
        return terminal_call(kwargs[payload_key])

    def call_at(index: int, payload: Any) -> Any:
        if index >= len(callbacks):
            return terminal_call(payload)

        callback = callbacks[index]
        next_called = False
        next_succeeded = False
        next_result: Any = None

        def next_call(next_payload: Any = None) -> Any:
            nonlocal next_called, next_succeeded, next_result
            # Single-use per frame: a second call would re-run the downstream provider/tool, so it
            # is a contract violation, not a retry.
            if next_called:
                raise RuntimeError(
                    f"Middleware '{kind}' callback "
                    f"{getattr(callback, '__name__', repr(callback))} called "
                    "next_call() more than once; downstream execution is single-use"
                )
            next_called = True
            try:
                next_result = call_at(index + 1, payload if next_payload is None else next_payload)
                next_succeeded = True
                return next_result
            except Exception as exc:
                raise _DownstreamExecutionError(exc) from exc

        call_kwargs = middleware_payload(**kwargs)
        call_kwargs[payload_key] = payload
        call_kwargs["next_call"] = next_call
        try:
            return callback(**PluginDispatchMixin._hook_callback_kwargs(callback, call_kwargs))  # narrow signatures, as hooks
        except _DownstreamExecutionError as exc:
            raise exc.original
        except Exception as exc:
            # Runs once per tool/LLM call: a mis-declared callback fails identically every time,
            # so it goes through the manager's warn-once reporter (#111922).
            manager._report_hook_failure(kind, callback, call_kwargs, exc, surface="Middleware")
            if next_succeeded:
                return next_result
            if next_called:
                raise
            return call_at(index + 1, payload)

    return call_at(0, kwargs[payload_key])
