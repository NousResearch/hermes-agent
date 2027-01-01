"""Compatibility helper for explicit agent stop producers."""

from __future__ import annotations

import contextlib
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)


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


def request_labelled_interrupt(agent: Any, message: str, *, tool_reason: str) -> None:
    """A plain (not hard) interrupt that names its system producer. An agent whose ``interrupt`` predates
    the label is stopped without it: a ``TypeError`` here would leave it running."""
    label = {"tool_reason": tool_reason} if _accepts_keyword(agent.interrupt, "tool_reason") else {}
    agent.interrupt(message, **label)


def request_children_hard_interrupt(agent: Any) -> None:
    """Stop only the children *agent* registered (background reviews, plugin session forks), never
    *agent* itself: they can outlive its turn, which a caller has already seen return."""
    lock = getattr(agent, "_active_children_lock", None)
    with lock if lock is not None else contextlib.nullcontext():
        children = list(getattr(agent, "_active_children", None) or ())
    for child in children:
        try:
            request_hard_interrupt(child)
        except Exception:  # health: allow BLE001 -- one child's failure must not spare its siblings
            logger.debug("Failed to interrupt a child of a returned turn", exc_info=True)
