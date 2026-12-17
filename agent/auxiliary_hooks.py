"""Plugin events for auxiliary LLM calls (#79733).

``pre_auxiliary_call`` / ``post_auxiliary_call`` fire once per physical provider attempt at the
relay boundary of ``agent.auxiliary_client`` — the funnel every auxiliary task (titling,
compression, MoA advisors/aggregator, vision, approval, ...) shares, retries and fallbacks
included — carrying the ``pre_api_request`` / ``post_api_request`` payload shape plus
``aux_task``. They are deliberately DISTINCT events: the main-loop ``*_api_request`` events stay
turn-scoped, so observability plugins keyed on turn identity never see auxiliary traffic unless
they subscribe to these. Observer-only (returns ignored) and fail-open: a raising or hung
callback is logged and the auxiliary call proceeds untouched.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Dict, Iterator, Optional

from agent.codex_responses_adapter import extract_developer_prompt
from agent.where_ran import note_model_call

logger = logging.getLogger(__name__)

PRE_AUXILIARY_CALL = "pre_auxiliary_call"
POST_AUXILIARY_CALL = "post_auxiliary_call"

# The session whose receipt an auxiliary attempt belongs to when it runs outside a model turn
# (manual ``/compress``, gateway hygiene, a prepare-ahead summary): bound by the work's owner.
_RECEIPT_SESSION: ContextVar[str] = ContextVar("aux_receipt_session", default="")
# Attempts the main loop notes as its own planner call (the MoA acting request): never noted here as auxiliary.
# Inside :func:`planner_attempts` each is held, in order, for :func:`settle_planner_attempts`.
_PLANNER_OWNED_TASKS = frozenset({"moa_aggregator"})
_PLANNER_ATTEMPTS: ContextVar[Optional[list]] = ContextVar("aux_planner_attempts", default=None)
# ``(aux_task, served)`` while a caller prices its own reply (a MoA advisor): failed attempts are noted
# as usual, the served one waits in ``served`` for :func:`note_priced_attempts` to note it with its price.
_CALLER_PRICED: ContextVar[Optional[tuple[str, list]]] = ContextVar("aux_caller_priced", default=None)


@contextmanager
def caller_priced(aux_task: str) -> Iterator[list]:
    """Hold back the successful *aux_task* attempts made inside this block so the caller notes each
    once, with the price it computes from the reply (:func:`note_priced_attempts`)."""
    served: list = []
    token = _CALLER_PRICED.set((aux_task, served))
    try:
        yield served
    finally:
        _CALLER_PRICED.reset(token)


def note_priced_attempts(served: list, cost_usd: Optional[float], cost_status: Optional[str]) -> None:
    """Note the attempts :func:`caller_priced` held back; the price belongs to the one that answered (last)."""
    for index, (session_id, aux_task, model, base_url) in enumerate(served):
        last = index == len(served) - 1
        note_model_call(session_id, kind="auxiliary", task=aux_task, model=model, base_url=base_url, ok=True,
                        cost_usd=cost_usd if last else None, cost_status=cost_status if last else None)
    served.clear()


@contextmanager
def planner_attempts() -> Iterator[list]:
    """Hold the planner-owned attempts made inside this block: ``{provider, model, base_url, api_mode, ok}``
    per physical request, retries and fallbacks included, in the order they finished."""
    attempts: list = []
    token = _PLANNER_ATTEMPTS.set(attempts)
    try:
        yield attempts
    finally:
        _PLANNER_ATTEMPTS.reset(token)


def settle_planner_attempts(attempts: list, session_id: str) -> Optional[dict[str, Any]]:
    """Every held attempt but the last was followed by another, so it failed (an error, or a reply the call
    rejected): each is noted as a failed planner request on the endpoint it went to. The last one is the
    request the main loop notes once, answered or failed; returned as its route, None when none was held."""
    if not attempts:
        return None
    *failed, last = attempts
    for attempt in failed:
        note_model_call(session_id, kind="planner", model=attempt["model"], base_url=attempt["base_url"], ok=False)
    attempts.clear()
    return {key: last[key] for key in ("provider", "model", "base_url", "api_mode")}


@contextmanager
def receipt_session(session_id: Any) -> Iterator[None]:
    """Attribute the auxiliary attempts made inside this block to *session_id*'s receipt (an empty
    id keeps the enclosing binding)."""
    token = _RECEIPT_SESSION.set(str(session_id or "") or _RECEIPT_SESSION.get())
    try:
        yield
    finally:
        _RECEIPT_SESSION.reset(token)


def _parent_turn_identity() -> dict[str, str]:
    """``session_id`` / ``task_id`` / ``turn_id`` / ``platform`` of the main turn this auxiliary
    call runs under, or empty strings for turn-less callers (cron, gateway idle work)."""
    ident = {"session_id": "", "task_id": "", "turn_id": "", "platform": ""}
    try:
        from agent.relay_runtime import current_turn

        turn = current_turn()
    except Exception:
        return ident
    if turn is None:
        return ident
    lease = getattr(turn, "lease", None)
    ident["session_id"] = str(getattr(lease, "session_id", "") or "")
    ident["platform"] = str(getattr(lease, "platform", "") or "")
    ident["task_id"] = str(getattr(turn, "task_id", "") or "")
    ident["turn_id"] = str(getattr(turn, "turn_id", "") or "")
    return ident


def _system_prompt(messages: Any, kwargs: dict[str, Any]) -> str:
    if isinstance(kwargs.get("system"), str):  # Anthropic
        return kwargs["system"]
    dev_prompt = extract_developer_prompt(messages)
    if dev_prompt is not None:
        return dev_prompt
    if isinstance(kwargs.get("instructions"), str):  # Responses
        return kwargs["instructions"]
    if isinstance(messages, list) and messages and isinstance(messages[0], dict):
        first = messages[0]
        if first.get("role") == "system" and isinstance(first.get("content"), str):
            return first["content"]
    return ""


def _usage_summary(response: Any) -> Optional[dict[str, Any]]:
    raw_usage = getattr(response, "usage", None)
    if response is None or not raw_usage:
        return None
    from dataclasses import asdict

    from agent.usage_pricing import normalize_usage

    # Every auxiliary attempt returns from ``chat.completions.create``: native adapters
    # (Codex Responses, Anthropic Messages) translate their usage to prompt/completion
    # tokens first, so the native api_mode/provider shape would read zeros here.
    cu = normalize_usage(raw_usage, api_mode="chat_completions")
    summary = asdict(cu)
    summary.pop("raw_usage", None)
    summary["prompt_tokens"] = cu.prompt_tokens
    summary["total_tokens"] = cu.total_tokens
    return summary


def _first_choice_message(response: Any) -> Any:
    choices = getattr(response, "choices", None)
    if isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        return None, None
    choice = choices[0]
    if isinstance(choice, dict):
        return choice.get("message"), choice.get("finish_reason")
    return getattr(choice, "message", None), getattr(choice, "finish_reason", None)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


class _AuxCallHooks:
    """Fires the pre/post pair for one provider attempt; the base payload is built once."""

    def __init__(
        self, *, aux_task: str, metadata: dict[str, Any], base_url: str, kwargs: dict[str, Any],
        provider: str, model: str, api_mode: str, streaming: bool,
    ) -> None:
        self.streaming = streaming
        self.kwargs = kwargs
        self.started_at = time.time()
        self.base: dict[str, Any] = dict(_parent_turn_identity())
        self.base.update(
            aux_task=aux_task,
            api_request_id=str(metadata.get("api_request_id") or ""),
            retry_count=int(metadata.get("retry_count") or 0),
            api_call_count=int(metadata.get("retry_count") or 0) + 1,
            model=model,
            provider=provider,
            base_url=base_url,
            api_mode=api_mode,
            streaming=streaming,
            started_at=self.started_at,
            message_count=len(kwargs.get("messages") or kwargs.get("input") or []),
        )
        if metadata.get("plugin_id"):  # a call a plugin asked for (ctx.side_question)
            self.base["plugin_id"] = str(metadata["plugin_id"])

    def pre(self) -> None:
        if not _has_hook(PRE_AUXILIARY_CALL):
            return
        from agent.api_request_hooks import ApiRequestHooksMixin as _Sanitize

        kwargs = self.kwargs
        messages = kwargs.get("messages")
        if not isinstance(messages, list):
            messages = kwargs.get("input")  # Responses API
        if not isinstance(messages, list):
            messages = []
        body = {k: v for k, v in kwargs.items() if k not in {"timeout", "http_client"}}
        total_chars = sum(len(str(_field(m, "content") or "")) for m in messages)
        _fire(
            PRE_AUXILIARY_CALL, **self.base,
            request_messages=list(messages),
            system_prompt=_system_prompt(messages, kwargs),
            tool_count=len(kwargs.get("tools") or []),
            approx_input_tokens=total_chars // 4,
            request_char_count=total_chars,
            max_tokens=kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
            request=_Sanitize._sanitize_hook_payload({"method": "POST", "body": body}),
        )

    def post(
        self, response: Any = None, error: Optional[BaseException] = None, *,
        normalized: Optional[tuple[Any, Any, Optional[dict[str, Any]]]] = None,
    ) -> None:
        """``normalized`` = ``(assistant_message, finish_reason, usage_summary)`` for a response
        that is not chat.completions-shaped (an agent transport's native reply)."""
        if not _has_hook(POST_AUXILIARY_CALL):
            return
        from agent.api_request_hooks import ApiRequestHooksMixin as _Sanitize

        ended_at = time.time()
        payload: dict[str, Any] = dict(
            self.base, ended_at=ended_at, api_duration=max(0.0, ended_at - self.started_at),
            error=None if error is None else f"{type(error).__name__}: {error}"[:2000],
            error_type=None if error is None else type(error).__name__,
            **_attempt_outcome(error, self.base.get("provider"), self.base.get("model")),
        )
        # A streamed response is handed back unconsumed (the MoA facade owns reassembly), so
        # there is no usage/finish_reason to report yet; ``streaming`` tells the observer why.
        if error is not None or self.streaming:
            payload.update(finish_reason=None, response_model=None, usage=None, response=None,
                           assistant_content_chars=0, assistant_tool_call_count=0)
        else:
            message, finish_reason, usage = normalized or (*_first_choice_message(response), _usage_summary(response))
            content = _field(message, "content") if message is not None else None
            tool_calls = (_field(message, "tool_calls") if message is not None else None) or []
            payload.update(
                finish_reason=finish_reason,
                response_model=_field(response, "model"),
                usage=usage,
                response=_Sanitize._sanitize_hook_payload({
                    "model": _field(response, "model"),
                    "finish_reason": finish_reason,
                    "assistant_message": {
                        "role": (_field(message, "role") if message is not None else None) or "assistant",
                        "content": content,
                        "tool_calls": tool_calls,
                    },
                    "usage": payload.get("usage"),
                }),
                assistant_content_chars=len(content) if isinstance(content, str) else 0,
                assistant_tool_call_count=len(tool_calls),
            )
        _fire(POST_AUXILIARY_CALL, **payload)


def _attempt_outcome(error: Optional[BaseException], provider: Any, model: Any) -> dict[str, str]:
    """Closed ``outcome`` + ``error_class`` for one attempt, from the aux classifier (never raises)."""
    if error is None:
        return {"outcome": "success", "error_class": "none"}
    from agent import auxiliary_call_outcome

    if auxiliary_call_outcome.is_cancellation(error):
        return {"outcome": "cancelled", "error_class": "none"}
    return {"outcome": "failed", "error_class": auxiliary_call_outcome.error_class(
        error, provider=str(provider or ""), model=str(model or ""))}


def _note_attempt_route(base_url: str) -> None:
    """Record the endpoint class of the attempt going out on the auxiliary logical call: the last
    attempt's class (after retries and fallback) is the one its route row reports. Class only."""
    try:
        from agent.auxiliary_client import _RELAY_AUX_CALL_CONTEXT
        from hermes_cli.observability.shared_metrics.route import provider_kind, route_class

        context = _RELAY_AUX_CALL_CONTEXT.get()
        if context is not None:
            context["local_model"] = provider_kind(context.get("provider"), base_url, "shipped") == "local"
        if context is not None and base_url:
            context["route_class"] = route_class(base_url)
        elif context is not None:  # no endpoint known: the row reads ``unknown``, not a stale class
            context.pop("route_class", None)
    except Exception:
        logger.debug("auxiliary route class unavailable", exc_info=True)


def _has_hook(name: str) -> bool:
    try:
        from hermes_cli.lifecycle import has_hook

        return has_hook(name)
    except Exception:
        return False


def _fire(name: str, **payload: Any) -> None:
    """Dispatch one event; a failing subscriber is logged, never propagated (the aux task's
    result must not depend on an observer)."""
    try:
        from hermes_cli.lifecycle import invoke_hook

        invoke_hook(name, **payload)
    except Exception:
        logger.warning("%s plugin hook failed for aux_task=%s; continuing",
                       name, payload.get("aux_task"), exc_info=True)


def _note_aux_attempt(
    aux_task: str, model: str, client: Any, *, ok: bool, provider: str = "", api_mode: str = "",
) -> None:
    """Note one auxiliary attempt on the receipt of the session it works for: the one bound by
    :func:`receipt_session`, else the turn it runs under (unowned work has none)."""
    base_url = str(getattr(client, "base_url", "") or "")
    if aux_task in _PLANNER_OWNED_TASKS:
        held = _PLANNER_ATTEMPTS.get()
        if held is not None:
            held.append({"provider": provider, "model": model, "base_url": base_url, "api_mode": api_mode, "ok": ok})
        return
    session_id = _RECEIPT_SESSION.get() or _parent_turn_identity()["session_id"]
    priced = _CALLER_PRICED.get()
    if ok and priced is not None and priced[0] == aux_task:
        priced[1].append((session_id, aux_task, model, base_url))
        return
    note_model_call(session_id, kind="auxiliary", task=aux_task, model=model, base_url=base_url, ok=ok)


def start_aux_call_hooks(**kw: Any) -> Optional[_AuxCallHooks]:
    """Fire ``pre_auxiliary_call`` for one attempt; the handle for :func:`finish_aux_call_hooks`,
    or None when nothing subscribes. For callers that drive the provider call themselves."""
    try:
        base_url = str(getattr(kw.pop("client", None), "base_url", "") or "")
        _note_attempt_route(base_url)  # even with no hook subscribed
        if not (_has_hook(PRE_AUXILIARY_CALL) or _has_hook(POST_AUXILIARY_CALL)):
            return None
        hooks = _AuxCallHooks(base_url=base_url, **kw)
        hooks.pre()
    except Exception:
        logger.warning("pre_auxiliary_call payload build failed; continuing", exc_info=True)
        return None
    return hooks


def finish_aux_call_hooks(
    hooks: Optional[_AuxCallHooks], response: Any = None, error: Any = None, *,
    normalized: Optional[tuple[Any, Any, Optional[dict[str, Any]]]] = None,
) -> None:
    """Fire the ``post_auxiliary_call`` paired with :func:`start_aux_call_hooks`."""
    if hooks is None:
        return
    try:
        hooks.post(response, error, normalized=normalized)
    except Exception:
        logger.warning("post_auxiliary_call payload build failed; continuing", exc_info=True)


def run_with_aux_hooks(
    call: Callable[[], Any], *, aux_task: str, metadata: dict[str, Any], client: Any,
    kwargs: dict[str, Any], provider: str, model: str, api_mode: str, streaming: bool = False,
    normalized: Optional[Callable[[Any], Any]] = None,
) -> Any:
    """Run one synchronous provider attempt between ``pre_auxiliary_call`` and
    ``post_auxiliary_call``; the exception (if any) is reported in ``post`` and re-raised.
    ``normalized(response)``, when given, builds the hooks' normalized view only when a hook listens."""
    hooks = start_aux_call_hooks(aux_task=aux_task, metadata=metadata, client=client, kwargs=kwargs,
                           provider=provider, model=model, api_mode=api_mode, streaming=streaming)
    try:
        response = call()
    except BaseException as exc:
        _note_aux_attempt(aux_task, model, client, ok=False, provider=provider, api_mode=api_mode)
        finish_aux_call_hooks(hooks, error=exc)
        raise
    _note_aux_attempt(aux_task, model, client, ok=True, provider=provider, api_mode=api_mode)
    if hooks is not None and normalized is not None:
        finish_aux_call_hooks(hooks, response, normalized=normalized(response))
    else:
        finish_aux_call_hooks(hooks, response=response)
    return response


async def arun_with_aux_hooks(
    call: Callable[[], Awaitable[Any]], *, aux_task: str, metadata: dict[str, Any], client: Any,
    kwargs: dict[str, Any], provider: str, model: str, api_mode: str,
) -> Any:
    """Async twin of :func:`run_with_aux_hooks`."""
    hooks = start_aux_call_hooks(aux_task=aux_task, metadata=metadata, client=client, kwargs=kwargs,
                           provider=provider, model=model, api_mode=api_mode, streaming=False)
    try:
        response = await call()
    except BaseException as exc:
        _note_aux_attempt(aux_task, model, client, ok=False, provider=provider, api_mode=api_mode)
        finish_aux_call_hooks(hooks, error=exc)
        raise
    _note_aux_attempt(aux_task, model, client, ok=True, provider=provider, api_mode=api_mode)
    finish_aux_call_hooks(hooks, response=response)
    return response


# An agent whose whole turn loop is auxiliary work (a plugin session fork) sets
# ``_loop_aux_task = (aux_task, metadata)``: each loop request then reports through
# pre/post_auxiliary_call instead of the turn-scoped pre/post_api_request.

def begin_loop_aux_attempt(agent: Any, api_kwargs: dict[str, Any], api_request_id: str) -> bool:
    """Fire ``pre_auxiliary_call`` for the loop request about to go out; False (nothing done) for a
    normal agent. An attempt still open here failed without a response (provider error, retry):
    its pair is closed first."""
    identity = getattr(agent, "_loop_aux_task", None)
    if not identity:
        return False
    end_loop_aux_attempt(agent, error=ConnectionError("attempt ended without a response"))
    aux_task, metadata = identity
    agent._loop_aux_hooks = start_aux_call_hooks(
        aux_task=aux_task, metadata={**metadata, "api_request_id": api_request_id}, client=agent.client,
        kwargs=api_kwargs, provider=str(agent.provider or ""), model=str(agent.model or ""),
        api_mode=str(agent.api_mode or ""), streaming=False,
    )
    return True


def end_loop_aux_attempt(
    agent: Any, response: Any = None, error: Optional[BaseException] = None, *,
    normalized: Optional[tuple[Any, Any, Optional[dict[str, Any]]]] = None,
) -> None:
    """Close the open :func:`begin_loop_aux_attempt` pair, if any (idempotent)."""
    hooks = getattr(agent, "_loop_aux_hooks", None)
    if hooks is None:
        return
    agent._loop_aux_hooks = None
    finish_aux_call_hooks(hooks, response, error, normalized=normalized)
