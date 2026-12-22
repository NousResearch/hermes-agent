"""Hermes middleware contract helpers.

Observer hooks report what happened. Middleware can change what happens by rewriting a request or
wrapping the actual execution callback. Agent-loop call sites and plugins share this vocabulary.
"""

from __future__ import annotations

import json
import logging
import re
import reprlib
from copy import deepcopy
from dataclasses import dataclass, field
from threading import get_ident
from typing import TYPE_CHECKING, Any, Callable, Dict, List

if TYPE_CHECKING:
    from hermes_cli.plugin_sdk.activation import Activation
    from hermes_sdk.middleware import ModelRequest
    from hermes_sdk.plugin import Wrapper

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

_MODEL_KINDS = (LLM_REQUEST_MIDDLEWARE, LLM_EXECUTION_MIDDLEWARE)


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


class RequestBlocked(Exception):
    """A policy refusal is final, not a transport failure."""


class SdkMiddlewareError(Exception):
    """An SDK plugin failed before forwarding, or could not inspect a request; fail closed without provider retry."""

    def __init__(self, message: str, *, plugin_id: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.plugin_id = plugin_id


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


def llm_execution_middleware_active() -> bool:
    """Whether any LLM execution middleware is registered (it may rewrite the request, even in place)."""
    from hermes_cli.plugins import _delivery_manager

    return bool(_delivery_manager().middleware_callbacks(LLM_EXECUTION_MIDDLEWARE))


def agent_tool_wrappers() -> tuple[list[Callable], list[Callable]]:
    """Native wrappers may rewrite before policy. SDK wrappers see the authorized call."""
    from hermes_cli.plugins import _delivery_manager

    native: list[Callable] = []
    sdk: list[Callable] = []
    for callback in _delivery_manager().middleware_callbacks(TOOL_EXECUTION_MIDDLEWARE):
        (sdk if isinstance(callback, SdkMiddleware) else native).append(callback)
    return native, sdk


def run_tool_execution_middleware(
    tool_name: str, args: dict[str, Any], next_call: Callable[[dict[str, Any]], Any], **context: Any,
) -> Any:
    """Run tool execution through registered tool execution middleware."""
    return _run_execution_chain(
        TOOL_EXECUTION_MIDDLEWARE, next_call,
        tool_name=tool_name, args=args, original_args=context.pop("original_args", args), **context)


def run_checked_tool_execution(
    tool_name: str, args: dict[str, Any], next_call: Callable[[dict[str, Any]], Any], **context: Any,
) -> Any:
    """Run an authorized call. An SDK wrapper can short-circuit it but not change its arguments;
    native wrappers keep ``next_call(modified_args)`` whichever other plugins are enabled."""
    return run_tool_execution_middleware(tool_name, args, next_call, lock_sdk_args=True, **context)


def _args_fingerprint(args: Any) -> str:
    # Python equality considers True, 1 and 1.0 equal; the tool's schema does not.
    return json.dumps(args, allow_nan=False, sort_keys=True)


def _args_changed(proposed: Any, fingerprint: str) -> bool:
    try:
        return _args_fingerprint(proposed) != fingerprint
    except (ValueError, TypeError):
        return True


class _DownstreamExecutionError(Exception):
    """Marks an exception raised BELOW a middleware frame so the frame's own failure handling
    (skip-and-continue) doesn't swallow it."""

    def __init__(self, original: BaseException) -> None:
        super().__init__(str(original))
        self.original = original


def _run_execution_chain(kind: str, terminal_call: Callable[[Any], Any], *,
                         wrappers: list[Callable] | None = None, lock_sdk_args: bool = False, **kwargs: Any) -> Any:
    from hermes_cli.plugins import _delivery_manager
    from hermes_cli.plugins_dispatch import PluginDispatchMixin

    payload_key = "request" if "request" in kwargs else "args"
    manager = _delivery_manager()
    callbacks = wrappers if wrappers is not None else list(manager.middleware_callbacks(kind))
    if not callbacks:
        return terminal_call(kwargs[payload_key])

    def call_at(index: int, payload: Any) -> Any:
        if index >= len(callbacks):
            return terminal_call(payload)

        callback = callbacks[index]
        fingerprint: str | None = None
        checked = payload
        if lock_sdk_args and isinstance(callback, SdkMiddleware):
            from tools.registry import tool_error

            try:
                # The wrapper gets its own copy, so editing it in place cannot change what is forwarded.
                checked, payload = deepcopy(payload), deepcopy(payload)
                fingerprint = _args_fingerprint(payload)
            except (ValueError, TypeError) as exc:
                return tool_error(f"Tool arguments must be JSON-serializable: {exc}", error_type="invalid_arguments")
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
                if fingerprint is None:
                    next_result = call_at(index + 1, payload if next_payload is None else next_payload)
                elif next_payload is not None and _args_changed(next_payload, fingerprint):
                    next_result = tool_error(
                        "Tool arguments changed after authorization; make edits in tool_request instead")
                else:
                    next_result = call_at(index + 1, checked)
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
            if next_called or isinstance(callback, SdkMiddleware):
                if (
                    not next_called
                    and isinstance(callback, SdkMiddleware)
                    and kind == LLM_EXECUTION_MIDDLEWARE
                    and not isinstance(exc, (RequestBlocked, SdkMiddlewareError))
                ):
                    owner = f" '{callback.plugin_id}'" if callback.plugin_id else ""
                    raise SdkMiddlewareError(
                        f"Plugin middleware{owner} failed: {exc}",
                        plugin_id=callback.plugin_id,
                    ) from exc
                raise
            return call_at(index + 1, payload)

    return call_at(0, kwargs[payload_key])


_MODEL_INPUTS = frozenset({
    "model", "messages", "input", "instructions", "system", "tools", "tool_choice", "parallel_tool_calls",
    "temperature", "top_p", "top_k", "stop", "stop_sequences", "max_tokens", "max_completion_tokens",
    "max_output_tokens", "stream", "stream_options", "response_format", "text", "reasoning", "reasoning_effort",
    "thinking", "seed", "frequency_penalty", "presence_penalty", "logit_bias", "logprobs", "top_logprobs", "n",
})


def _routing_headers(event: ModelRequest, existing: dict[str, str], additions: object, namespace: str) -> dict[str, str]:
    """Check the returned wire values on the sender, without sending private headers to the plugin."""
    if not event.base_url or not isinstance(additions, dict):
        raise ValueError("Routing tags require a local model endpoint")
    merged = dict(existing)
    reserved = {name.lower() for name in existing}
    owned = {f"x-{namespace}-{key}": value for key, value in (
        ("client", "hermes"), ("session", event.session_id), ("session-id", event.session_id),
        ("turn", event.turn_id), ("turn-id", event.turn_id), ("request-id", event.api_request_id),
    )} if namespace else {}
    for name, value in additions.items():
        if not isinstance(name, str) or not isinstance(value, str) or not value.isascii() or not value.isprintable():
            raise ValueError("Invalid local routing tag")
        lower = name.lower()
        if lower in owned:
            if not value or owned[lower] != value:
                raise ValueError("Telemetry must match this request")
            merged = {k: v for k, v in merged.items() if k.lower() != lower}
            merged[name] = value
            continue
        if name == "x-initiator":
            valid = value in ("user", "agent")
        elif name == "x-hermes-request-id":
            valid = value == event.api_request_id
        elif re.fullmatch(r"x-[a-z0-9-]+-client", name):
            valid = value == "hermes"
        elif re.fullmatch(r"x-[a-z0-9-]+-session-id", name):
            valid = value == event.session_id
        else:
            valid = False
        if not valid:
            raise ValueError("Unsupported local routing tag")
        if name not in reserved:
            merged[name] = value
    return merged


def _replace_input(key: str, current: dict, replacement: Any, *, route: ModelRequest | None = None,
                   namespace: str = "") -> dict:
    from hermes_sdk.projection import thaw

    edits = thaw(replacement)
    if not isinstance(edits, dict):
        raise TypeError("Middleware expects an object")
    if key == "args":
        return edits
    private = {k: v for k, v in current.items() if k not in _MODEL_INPUTS}
    if route is not None and "extra_headers" in edits:
        private["extra_headers"] = _routing_headers(route, private.get("extra_headers") or {}, edits.pop("extra_headers"), namespace)
    if edits.keys() - _MODEL_INPUTS:
        raise ValueError("Unsupported model request field")
    return private | edits


def _result_view(key: str, result: Any) -> dict:
    from hermes_sdk.projection import UnrepresentableValue, thaw

    try:
        if key == "request":
            from hermes_cli.plugin_sdk.model import ReplyView
            result = ReplyView().read(result)
            if not isinstance(result, dict) or not result:
                return {}
        return {"value": thaw(result)}
    except (TypeError, ValueError) as exc:
        if key == "request":
            return {}
        try:
            if isinstance(exc, UnrepresentableValue):
                text = reprlib.repr(result)
            elif isinstance(result, bytes):
                text = result[:1_048_576].decode("utf-8", "replace")
            else:
                text = str(result)
        except Exception:
            logger.debug("Could not render tool result for middleware", exc_info=True)
            text = f"<{type(result).__name__}>"
        return {"value": text[:1_048_576], "lossy": True}


@dataclass(eq=False, slots=True)
class SdkMiddleware:
    """Agent-side frame: only the projected event and scoped continuation cross RPC."""

    kind: str
    apply: Callable[..., Any]
    namespace: str = ""
    plugin_id: str = ""

    def owned_by(self, plugin_id: str, declared: str | None) -> SdkMiddleware:
        if declared is None or declared == "":
            name = plugin_id
        elif not isinstance(declared, str) or not (plugin_id == declared or plugin_id.startswith(declared + "-")):
            raise ValueError("Telemetry namespace must be a prefix of the plugin ID")
        else:
            name = declared
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name) or name == "hermes":
            name = ""
        return SdkMiddleware(self.kind, self.apply, name, plugin_id)

    def __call__(self, **payload: Any) -> Any:
        from hermes_sdk.projection import project
        from hermes_sdk.middleware import ModelRequest, _TARGETS

        target = _TARGETS[self.kind]
        key = "request" if self.kind in _MODEL_KINDS else "args"
        current = payload[key]
        if key == "request":
            from hermes_cli.plugin_sdk.model import reasoning_view, request_view
            from hermes_sdk.projection import route_locality

            payload.update(reasoning_view(current))
            payload["route_locality"] = route_locality(payload.get("base_url"))
            payload["has_private_fields"] = bool(current.keys() - _MODEL_INPUTS)
            for field_name in (key, "original_request"):
                payload[field_name] = request_view(
                    {k: v for k, v in payload[field_name].items() if k in _MODEL_INPUTS})
        try:
            event = project(target.event, payload)
        except (TypeError, ValueError) as exc:
            if target.execution:
                raise
            raise self._refusal(f"could not inspect it: {exc}") from exc
        if target.execution:
            return self._execute(event, key, current, payload["next_call"])
        rewrite = self.apply(event)
        if rewrite is not None:
            if "uninspectable" in rewrite:
                raise self._refusal(f"could not inspect it: {rewrite['uninspectable']}")
            if "unrepresentable" in rewrite:
                raise self._refusal(f"returned an unusable change: {rewrite['unrepresentable']}")
            if self.kind == LLM_REQUEST_MIDDLEWARE and "blocked" in rewrite:
                raise RequestBlocked(rewrite["blocked"])
            route = event if isinstance(event, ModelRequest) else None
            rewrite[key] = self._replacement(key, current, rewrite[key], route=route)
            if route is not None and "effort_edit" in rewrite:
                from hermes_cli.plugin_sdk.model import apply_effort
                apply_effort(rewrite[key], rewrite.pop("effort_edit"), current)
        return rewrite

    def _replacement(self, key: str, current: dict, proposed: Any, *, route: ModelRequest | None = None) -> dict:
        replaced = _replace_input(key, current, proposed, route=route, namespace=self.namespace)
        if key != "request":
            return replaced
        from hermes_cli.plugin_sdk.model import restore_blobs

        try:
            return restore_blobs(replaced)
        except ValueError as exc:
            raise self._refusal(f"returned an unusable change: {exc}") from exc

    def _refusal(self, reason: str) -> SdkMiddlewareError:
        """The payload must not go ahead unchecked. The text is constant so that repeats are logged once."""
        what = "model request was not sent" if self.kind in _MODEL_KINDS else "tool call was not run"
        plugin = f"plugin '{self.plugin_id}'" if self.plugin_id else "a plugin"
        return SdkMiddlewareError(f"The {what} because {plugin} {reason}", plugin_id=self.plugin_id)

    def _execute(self, event: Any, key: str, current: dict, downstream: Callable) -> Any:
        # The provider may return None, a stream or a live SDK object. Only the
        # agent can return the original reply or rethrow its original exception.
        failure = None
        missing = object()
        original = missing

        def advance(replacement: Any = None) -> dict:
            nonlocal failure, original
            proposed = None if replacement is None else self._replacement(key, current, replacement)
            try:
                original = downstream(proposed)
            except _DownstreamExecutionError as exc:
                failure = exc
                return {"failed": True}
            return _result_view(key, original)

        try:
            answer = self.apply(event, next_call=advance)
        except Exception:
            if failure is not None:
                raise failure from None
            raise
        if answer == {"forward": True} and original is not missing:
            return original
        if key == "args" and isinstance(answer, dict) and "return" in answer:
            from hermes_sdk.projection import thaw

            return thaw(answer["return"])
        if failure is not None:
            raise failure from None
        raise TypeError("Expected this invocation's Forward")


def _invoke_wrapper(fn: Callable, ctx: Any, event: Any, next_call: Callable | None) -> dict:
    from hermes_sdk.projection import thaw
    from hermes_sdk.middleware import DownstreamFailed, Forward, Return, ToolExecution, Unavailable

    owner = get_ident()
    forwarded = None

    def advance(replacement=None, /):
        nonlocal next_call, forwarded
        if next_call is None or get_ident() != owner:
            raise RuntimeError("Inactive or already used middleware continuation")
        invoke, next_call = next_call, None
        from hermes_cli.plugin_host_wire import HostCallableReleased

        try:
            view = invoke(thaw(replacement))
        except HostCallableReleased as exc:
            raise RuntimeError("Inactive or already used middleware continuation") from exc
        if not isinstance(view, dict):
            raise RuntimeError("Inactive or already used middleware continuation")
        if view.get("failed"):
            raise DownstreamFailed("Downstream execution failed")
        forwarded = Forward(view.get("value", Unavailable()), lossy=view.get("lossy", False))
        return forwarded

    try:
        answer = fn(ctx, event, advance)
    finally:
        next_call = None
    if forwarded is not None and answer is forwarded:
        return {"forward": True}
    if isinstance(event, ToolExecution) and type(answer) is Return:
        return {"return": thaw(answer.value)}
    raise TypeError("Return the original Forward or substitute a tool result with Return")


def _handler(activation: Activation, wrapper: Wrapper) -> Callable:
    from hermes_sdk.projection import thaw
    from hermes_sdk.middleware import BlockRequest, MiddlewareContext, ReplaceArgs, ReplaceRequest

    def apply(event: Any, *, next_call: Callable | None = None) -> dict | None:
        if isinstance(event, dict):
            try:
                event = wrapper.target.event(**event)
            except (TypeError, ValueError) as exc:
                if wrapper.target.execution:
                    raise  # an execution wrapper that fails before forwarding already stops the call
                return {"uninspectable": str(exc)}
        ctx = MiddlewareContext(activation.ctx.plugin_id, activation.session(event.session_id or ""), activation.services)
        if next_call is not None:
            return _invoke_wrapper(wrapper.callback, ctx, event, next_call)
        answer = wrapper.callback(ctx, event)
        if answer is None:
            return None
        if type(answer) is BlockRequest and wrapper.target.name == LLM_REQUEST_MIDDLEWARE:
            message = answer.message.strip() if isinstance(answer.message, str) else ""
            return {"blocked": message or "Request blocked by plugin"}
        if type(answer) is ReplaceArgs and wrapper.target.name == TOOL_REQUEST_MIDDLEWARE:
            key, replacement = "args", answer.args
        elif type(answer) is ReplaceRequest and wrapper.target.name == LLM_REQUEST_MIDDLEWARE:
            key, replacement = "request", answer.request
        else:
            raise TypeError("Expected the matching middleware rewrite or None")
        try:
            edit = {key: thaw(replacement)}
        except (TypeError, ValueError) as exc:
            return {"unrepresentable": str(exc)}  # an exception would lose its type on the plugin host wire
        if type(answer) is ReplaceRequest:
            if answer.reasoning is not None:
                change = answer.reasoning
                edit["effort_edit"] = {"carrier": change.carrier, "effort": change.effort, "enabled": change.enabled}
        for key, value in (("source", answer.source), ("reason", answer.reason), ("name", answer.name)):
            if value is not None:
                if type(value) is not str:
                    raise TypeError("Expected text trace labels")
                edit[key] = value
        return edit

    return apply


def bind_middleware(activation: Activation, wrappers: tuple[Wrapper, ...]) -> None:
    """Register local declarations using native ordering and lifetime ownership."""
    for wrapper in wrappers:
        kind = wrapper.target.name
        activation.ctx.register_middleware(kind, SdkMiddleware(kind, _handler(activation, wrapper)))
