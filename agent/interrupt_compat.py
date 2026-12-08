"""Compatibility helper for explicit agent stop producers."""

from __future__ import annotations

import contextlib
import inspect
from typing import Any


def _accepts_keyword(callable_obj: Any, name: str) -> bool:
    """Return whether a callable explicitly supports a keyword argument."""
    try:
        parameters = inspect.signature(callable_obj).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind is not inspect.Parameter.POSITIONAL_ONLY)
        for p in parameters
    )


def _accepts_message(callable_obj: Any) -> bool:
    """Whether a callable has a positional parameter (or ``*args``) to put ``message`` in; an
    unreadable signature is assumed to."""
    try:
        parameters = inspect.signature(callable_obj).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL) for p in parameters)


def request_hard_interrupt(
    agent: Any,
    message: str | None = None,
    *,
    tool_reason: str | None = None,
) -> bool:
    """Request an explicit stop, falling back to the legacy interrupt ABI.

    New agents expose ``hard_interrupt(message=None)``; third-party agents and old test
    doubles may only expose ``interrupt(message=None)`` and must not receive keyword
    arguments they do not know. ``message`` is withheld from a callable whose signature shows
    no positional parameter: a surface with a bare ``interrupt()`` (an RPC facade, a test seam)
    is still stopped instead of raising ``TypeError`` into the shutdown that asked.
    ``tool_reason`` is a trusted, fixed category that may be
    exposed in model-visible tool cancellation output, forwarded only when the callable
    explicitly supports it. Returns ``False`` only when neither callable is available.
    """
    # Static lookup first: a dynamic ``__getattr__`` proxy (unspecced MagicMock, RPC
    # facade) must not be treated as genuinely implementing the new ABI.
    try:
        inspect.getattr_static(agent, "hard_interrupt")
    except AttributeError:
        interrupt = None
    else:
        interrupt = getattr(agent, "hard_interrupt", None)
    if not callable(interrupt):
        interrupt = getattr(agent, "interrupt", None)
    if not callable(interrupt):
        return False
    kwargs = {}
    if tool_reason is not None and _accepts_keyword(interrupt, "tool_reason"):
        kwargs["tool_reason"] = tool_reason
    if message is None or not _accepts_message(interrupt):
        interrupt(**kwargs)
    else:
        interrupt(message, **kwargs)
    return True


def _static_callable(agent: Any, name: str):
    """Return a genuinely defined callable on *agent*, ignoring dynamic ``__getattr__`` proxies."""
    if agent is None:
        return None
    try:
        inspect.getattr_static(agent, name)
    except AttributeError:
        return None
    method = getattr(agent, name, None)
    return method if callable(method) else None


def reopen_steer(agent: Any) -> None:
    """Re-open steer acceptance on *agent* if it implements turn-end sealing."""
    method = _static_callable(agent, "_reopen_steer")
    if method is not None:
        method()


def seal_steer(agent: Any) -> None:
    """Seal steer acceptance on *agent* if it implements turn-end sealing."""
    method = _static_callable(agent, "_seal_steer")
    if method is not None:
        method()


def is_steer_sealed(agent: Any) -> bool:
    """Whether *agent* has sealed steer acceptance for its finished turn."""
    if agent is None:
        return False
    try:
        return inspect.getattr_static(agent, "_steer_sealed") is True
    except AttributeError:
        return False


def seal_and_attach_leftover_steer(agent: Any, result: Any) -> None:
    """Atomically seal steer acceptance and attach any undrained ticketless steer to *result*."""
    drain = _static_callable(agent, "_drain_leftover_steer")
    leftover = drain() if drain is not None else None
    if drain is None:
        seal_steer(agent)
    if leftover and isinstance(result, dict):
        existing = (result.get("pending_steer") or "").strip()
        result["pending_steer"] = f"{existing}\n{leftover}" if existing else leftover


@contextlib.contextmanager
def turn_steer_window(agent: Any):
    """Open steer acceptance for a turn and guarantee sealing on every exit path."""
    reopen_steer(agent)
    try:
        yield
    finally:
        seal_steer(agent)
