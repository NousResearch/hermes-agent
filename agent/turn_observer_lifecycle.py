"""Balance observed turns when an early return or exception skips the finalizer."""

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from agent.error_classifier import FailoverReason

logger = logging.getLogger(__name__)


@dataclass
class _Observation:
    agent: Any
    pending: dict | None = None
    result: dict | None = None


_current: ContextVar[_Observation | None] = ContextVar("turn_observation", default=None)

_PROVIDER_FAILURE_CLASSES = frozenset(reason.value for reason in FailoverReason)


def turn_failure_fields(result: dict | None, *, interrupted: bool) -> dict[str, Any]:
    """``on_session_end`` failure fields: the classifier's closed reason, its retry verdict, the
    known limit reset (epoch) and the failed requests on the last route, for a turn that failed on a
    provider error. All ``None`` otherwise (success, interruption, a local failure). These four
    fields hold only the classifier's closed reason, a bool and numbers, never provider response
    text; the other ``on_session_end`` fields are unchanged by them."""
    result = result or {}
    failure_class = result.get("failure_reason")
    if interrupted or not result.get("failed") or failure_class not in _PROVIDER_FAILURE_CLASSES:
        return dict.fromkeys(("failure_class", "failure_retryable", "failure_resets_at", "failure_attempts"))
    retryable, resets_at, attempts = (result.get(k) for k in ("failure_retryable", "failure_resets_at", "failure_attempts"))
    return {
        "failure_class": failure_class,
        "failure_retryable": retryable if isinstance(retryable, bool) else None,
        "failure_resets_at": resets_at if isinstance(resets_at, (int, float)) and not isinstance(resets_at, bool) else None,
        "failure_attempts": attempts if isinstance(attempts, int) and not isinstance(attempts, bool) else None,
    }


def turn_conversation_id(agent) -> str | None:
    """``conversation_id`` for ``on_session_end``. A failed lookup never costs the plugins the event."""
    try:
        from agent.prompt_cache_scope import conversation_id
        return conversation_id(agent) or None
    except Exception:
        logger.debug("Turn-end conversation lookup failed", exc_info=True)
        return None


def mark_turn_started(agent, **identity) -> None:
    observation = _current.get()
    if observation is not None and observation.agent is agent:
        observation.pending = identity


def mark_turn_finished(agent, turn_id) -> None:
    observation = _current.get()
    if (observation is not None and observation.agent is agent
            and observation.pending is not None
            and observation.pending["turn_id"] == turn_id):
        observation.pending = None


@contextmanager
def observe_turn_completion(agent):
    observation = _Observation(agent)
    token = _current.set(observation)
    error = None
    try:
        yield observation
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            if observation.pending is not None:
                from hermes_cli.lifecycle import invoke_hook

                result = observation.result or {}
                interrupted = isinstance(error, (KeyboardInterrupt, InterruptedError, asyncio.CancelledError))
                interrupted = interrupted or bool(result.get("interrupted"))
                completed = bool(result.get("completed", False)) and error is None and not interrupted
                # The native Codex runtime reports a failed turn as ``completed: False`` + ``error``, no ``failed``.
                failed = not interrupted and (
                    error is not None or bool(result.get("failed")) or (not completed and bool(result.get("error"))))
                invoke_hook(
                    "on_session_end", **observation.pending,
                    completed=completed, failed=failed, interrupted=interrupted,
                    conversation_id=turn_conversation_id(agent),
                    turn_exit_reason=result.get("turn_exit_reason") or result.get("failure_reason") or (
                        "interrupted" if interrupted else "exception" if error is not None else "early_return"
                    ),
                    **turn_failure_fields(result, interrupted=interrupted),
                )
        except Exception:
            logger.warning("Turn-end observer notification failed", exc_info=True)
        finally:
            _current.reset(token)
