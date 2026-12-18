"""Hermes middleware contract helpers.

Observer hooks report what happened. Middleware can change what happens by rewriting a request or
wrapping the actual execution callback. Agent-loop call sites and plugins share this vocabulary.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter, deque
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

    def __init__(self, message: str, *, unavailable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        # True when the policy could not decide (raised, timed out, invalid answer) and the
        # configured on_unavailable is "block": an outage, never a recorded denial.
        self.unavailable = unavailable

    def as_caller_error(self) -> ModelCallDenied:
        """The ``Exception`` an auxiliary caller sees for this block."""
        return (ModelCallPolicyUnavailable if self.unavailable else ModelCallDenied)(self.message)


class ModelCallDenied(RuntimeError):
    """What an auxiliary caller (``call_llm``) sees when a policy blocked its request."""


class ModelCallPolicyUnavailable(ModelCallDenied):
    """The request was held because the policy could not be evaluated (not an explicit denial)."""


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


_MODEL_CALL_POLICY_MODES = ("enforce", "shadow")
_MODEL_CALL_POLICY_ON_UNAVAILABLE = ("block", "allow")
_MODEL_CALL_POLICY_RECENT_MAX = 200
_model_call_policy_lock = threading.Lock()
_model_call_policy_counts: Counter = Counter()
_model_call_policy_recent: deque = deque(maxlen=_MODEL_CALL_POLICY_RECENT_MAX)


def _model_call_policy_settings() -> tuple[str, str]:
    """``plugins.model_call_policy`` ``(mode, on_unavailable)`` for the active profile. Anything
    missing or unrecognised keeps the fail-closed default ``("enforce", "block")``."""
    from hermes_cli.config import load_config_readonly

    try:
        cfg = ((load_config_readonly() or {}).get("plugins") or {}).get("model_call_policy") or {}
    except Exception:
        logger.warning("plugins.model_call_policy unreadable; enforcing and blocking on outage", exc_info=True)
        return "enforce", "block"
    cfg = cfg if isinstance(cfg, dict) else {}
    mode = str(cfg.get("mode") or "enforce").strip().lower()
    on_unavailable = str(cfg.get("on_unavailable") or "block").strip().lower()
    if mode not in _MODEL_CALL_POLICY_MODES:
        logger.warning("plugins.model_call_policy.mode %r is not enforce|shadow; using enforce", mode)
        mode = "enforce"
    if on_unavailable not in _MODEL_CALL_POLICY_ON_UNAVAILABLE:
        logger.warning("plugins.model_call_policy.on_unavailable %r is not block|allow; using block", on_unavailable)
        on_unavailable = "block"
    return mode, on_unavailable


def _classify_policy_results(results: list[Any]) -> tuple[str, str, str]:
    """``(outcome, reason, message)``: ``denied`` on any explicit block (it wins over an outage
    from another callback), ``unavailable`` on a dispatcher-synthesized block (timeout / raise) or
    an answer that is neither None, ``{"action": "allow"}`` nor a block, else ``allowed``."""
    outage: tuple[str, str, str] | None = None
    for result in results:
        if isinstance(result, dict) and result.get("action") == "block" and not result.get("unavailable"):
            message = result.get("message")
            message = message.strip()[:500] if isinstance(message, str) else ""
            return "denied", "rule", message or _DEFAULT_MODEL_CALL_BLOCK_MESSAGE
        if outage is None and isinstance(result, dict) and result.get("action") == "block":
            outage = ("unavailable", str(result.get("unavailable")), str(result.get("message") or ""))
        elif outage is None and not (isinstance(result, dict) and result.get("action") == "allow"):
            outage = ("unavailable", "invalid", f"{MODEL_CALL_POLICY_HOOK} returned an invalid answer")
    return outage or ("allowed", "", "")


def _record_model_call_policy_outcome(outcome: str, action: str, reason: str, mode: str, context: dict) -> None:
    """Count and log one non-allowed decision by request id (allowed ones are only counted)."""
    record = {
        "outcome": outcome, "action": action, "reason": reason, "mode": mode,
        "api_request_id": str(context.get("api_request_id") or ""), "session_id": str(context.get("session_id") or ""),
        "call_kind": str(context.get("call_kind") or "conversation"),
    }
    with _model_call_policy_lock:
        _model_call_policy_counts[f"{outcome}:{action}"] += 1
        if outcome != "allowed":
            _model_call_policy_recent.append(record)
    if outcome != "allowed":
        logger.warning(
            "%s outcome=%s action=%s reason=%s mode=%s api_request_id=%s session_id=%s call_kind=%s",
            MODEL_CALL_POLICY_HOOK, outcome, action, reason, mode, record["api_request_id"],
            record["session_id"], record["call_kind"])


def model_call_policy_outcomes() -> dict[str, int]:
    """Process counters keyed ``<outcome>:<action>`` (``denied``/``unavailable``/``allowed`` x
    ``blocked``/``skipped``/``sent``); ``skipped`` = would have blocked, but shadow mode or
    ``on_unavailable: allow`` let the request through."""
    with _model_call_policy_lock:
        return dict(_model_call_policy_counts)


def recent_model_call_policy_outcomes() -> list[dict[str, str]]:
    """The last denied/unavailable decisions (oldest first), one row per request id."""
    with _model_call_policy_lock:
        return list(_model_call_policy_recent)


def reset_model_call_policy_outcomes() -> None:
    with _model_call_policy_lock:
        _model_call_policy_counts.clear()
        _model_call_policy_recent.clear()


def gate_model_call(request: Any, **context: Any) -> None:
    """Ask ``pre_model_call_policy`` plugins about ONE provider attempt; raise
    :class:`ModelCallBlocked` on an explicit ``{"action": "block", "message": ...}``.

    No registered callback = no work and no behaviour change. A callback that raises, times out or
    answers something invalid is an OUTAGE, recorded apart from a denial: it blocks by default
    (``unavailable=True`` on the exception) and is let through only under an explicit
    ``plugins.model_call_policy.on_unavailable: allow``. ``mode: shadow`` records every decision and
    never blocks. Neither setting touches ``pre_tool_call``."""
    from hermes_cli import lifecycle

    try:
        if not lifecycle.has_hook(MODEL_CALL_POLICY_HOOK):
            return
    except Exception:
        logger.warning("Unable to inspect %s; sending the request", MODEL_CALL_POLICY_HOOK, exc_info=True)
        return
    payload = _model_call_policy_payload(request, **context)
    try:
        results = lifecycle.invoke_hook(MODEL_CALL_POLICY_HOOK, **payload)
        outcome, reason, message = _classify_policy_results(results)
    except Exception as exc:
        logger.warning("%s dispatch failed", MODEL_CALL_POLICY_HOOK, exc_info=True)
        outcome, reason = "unavailable", "dispatch"
        message = f"{MODEL_CALL_POLICY_HOOK} could not be evaluated: {type(exc).__name__}"
    if outcome == "allowed":
        _record_model_call_policy_outcome(outcome, "sent", reason, "", payload)
        return
    mode, on_unavailable = _model_call_policy_settings()
    enforce = mode == "enforce" and (outcome == "denied" or on_unavailable == "block")
    _record_model_call_policy_outcome(outcome, "blocked" if enforce else "skipped", reason, mode, payload)
    if enforce:
        raise ModelCallBlocked(message, unavailable=outcome == "unavailable")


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
