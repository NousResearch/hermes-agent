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


PROVIDER_ID_BUILTIN = "builtin"
PROVIDER_ID_ALIAS = "alias"
PROVIDER_ID_CUSTOM = "custom"


def _builtin_provider_id(name: str) -> str:
    """The built-in provider id *name* normalises to, or "" when it is no registry provider.

    A ``providers:`` entry (ProviderDef source ``user-config``) is a custom endpoint, not a built-in.
    """
    from hermes_cli.providers import get_provider, normalize_provider

    canonical = normalize_provider(name)
    pdef = get_provider(canonical, allow_network=False) if canonical else None
    return canonical if pdef is not None and pdef.source != "user-config" else ""


def _custom_namespace(name: Any) -> str:
    """Canonical ``custom:<key>`` namespace for a custom provider name or identity."""
    from hermes_cli.providers import custom_provider_slug

    return custom_provider_slug(str(name or ""))


def _configured_custom_identity(spelling: str) -> str:
    """Canonical ``custom:<key>`` for a configured ``providers:`` / ``custom_providers:`` entry
    matching *spelling*, else "".

    Reuses the runtime resolver's configured-entry lookup (``providers:`` first, then the legacy
    list) so a matching entry wins over a built-in name or alias of the same spelling and keeps
    the canonical ``custom:<key>`` identity session persistence already stores.
    """
    name = str(spelling or "").strip()
    if not name:
        return ""
    from hermes_cli import runtime_provider as rp
    from hermes_cli.providers import custom_provider_slug

    try:
        entry = rp._get_named_custom_provider(name, resolve_credentials=False)
    except Exception:
        logger.debug("Configured custom provider lookup failed for %r", name, exc_info=True)
        return ""
    if not entry:
        return ""
    return custom_provider_slug(str(entry.get("name") or ""), str(entry.get("provider_key") or ""))


def _identity_from_spelling(spelling: str) -> tuple[str, str]:
    """Resolve one provider spelling through the canonical namespace rules.

    Reached only after the configured-entry lookup, for resolved built-in ids/aliases and raw
    ``custom:<name>`` spellings (e.g. one written by fallback activation).
    """
    low = spelling.strip().lower()
    if low.startswith("custom:"):
        name = low.split(":", 1)[1].strip()
        if not name:
            return PROVIDER_ID_CUSTOM, PROVIDER_ID_CUSTOM
        builtin = _builtin_provider_id(name)
        return (builtin, PROVIDER_ID_ALIAS) if builtin else (_custom_namespace(name), PROVIDER_ID_CUSTOM)
    builtin = _builtin_provider_id(low)
    return (builtin, PROVIDER_ID_BUILTIN) if builtin else (low, PROVIDER_ID_CUSTOM)


def provider_identity(provider: Any, *, base_url: Any = "", model: Any = "",
                      requested: Any = "") -> tuple[str, str]:
    """Resolved ``(provider_id, provider_id_source)`` for the llm middleware context.

    The context carries ``provider`` as the config spelling (``nous`` | ``custom`` | ``custom:<name>``).
    Only the host can resolve what it means, so this reuses the runtime resolver's configured-entry
    lookup and the canonical custom-identity helpers rather than inferring from the spelling alone:
    a configured ``providers:`` / ``custom_providers:`` entry keeps its canonical ``custom:<key>``
    identity (even when the key collides with a built-in name or alias), a bare ``custom`` is
    identified by its requested provider or its endpoint/model, and ``custom:<builtin>`` without a
    configured entry is an alias of the built-in provider.

    ``source``: ``"builtin"`` (a built-in provider id), ``"alias"`` (``custom:<builtin>`` or an
    endpoint-resolved built-in), or ``"custom"`` (a configured/named custom endpoint in the
    ``custom:<key>`` namespace; bare ``custom`` when nothing identifies it).
    """
    low = str(provider or "").strip().lower()
    req_low = str(requested or "").strip().lower()
    url = str(base_url or "").strip()
    mdl = str(model or "").strip()

    if not low and not req_low:
        return "", ""

    # Host precedence: a configured entry named by the live provider or the requested spelling is
    # the user's target, including a key that collides with a built-in alias/canonical name. Its
    # canonical custom:<key> identity keeps it from collapsing onto that built-in's namespace.
    for spelling in dict.fromkeys((low, req_low)):
        if spelling and spelling != "auto":
            identity = _configured_custom_identity(spelling)
            if identity:
                return identity, PROVIDER_ID_CUSTOM

    if not low:
        return _identity_from_spelling(req_low)

    if low == "custom":
        # Bare custom: requested may name a configured entry (handled above), a built-in alias,
        # or nothing. Endpoint/model ownership goes through the canonical session-identity helper,
        # which disambiguates entries sharing one URL by the model being served.
        if req_low and req_low not in {"custom", "auto"}:
            if req_low.startswith("custom:"):
                return _identity_from_spelling(req_low)
            builtin = _builtin_provider_id(req_low)
            if builtin:
                return builtin, PROVIDER_ID_BUILTIN
            return _custom_namespace(req_low), PROVIDER_ID_CUSTOM
        if url or mdl:
            try:
                from hermes_cli.runtime_provider import canonical_custom_identity

                identity = canonical_custom_identity(
                    base_url=url or None, model=mdl or None, requested="custom")
            except Exception:
                logger.debug("Canonical custom provider identity lookup failed", exc_info=True)
                identity = None
            if identity and identity.lower() != "custom":
                return _custom_namespace(identity), PROVIDER_ID_CUSTOM
            if url:
                try:
                    from agent.model_metadata import _infer_provider_from_url
                    from hermes_cli.providers import normalize_provider

                    inferred = _infer_provider_from_url(url, metadata=False)
                except Exception:
                    logger.debug("Endpoint provider inference failed", exc_info=True)
                    inferred = ""
                if inferred:
                    return normalize_provider(inferred), PROVIDER_ID_ALIAS
        return PROVIDER_ID_CUSTOM, PROVIDER_ID_CUSTOM

    return _identity_from_spelling(low)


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
