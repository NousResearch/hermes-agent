"""Who started this run — the initiator recorded on every ``audit_events`` row.

Pattern from OpenBot (``docs/architecture.md`` "What started a run" + ``server/src/audit.ts``):
the initiator is a property of the RUN, decided by the process that started it — never by
the model and never from tool arguments. Here it resolves from the same session-scoped
detectors the approval gate uses (cron session marker, finite ``-q`` turn, unattended
platform), so cron / ``-q`` / webhook-style runs are recognised identically everywhere,
including gateway child processes via the env fallback.

Vocabulary: ``person`` (default — somebody was in the room) | ``cron`` | ``single_query`` |
``unattended``. ``root_kind`` preserves the root run's kind across delegation hops
(child threads inherit the contextvars via propagate_context_to_thread).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional

# person | cron | single_query | unattended
INITIATOR_KINDS = ("person", "cron", "single_query", "unattended")


@dataclass(frozen=True)
class RunInitiator:
    kind: str  # one of INITIATOR_KINDS
    id: str = ""          # session key / job id / platform, when known
    root_kind: str = ""   # root run's kind; defaults to kind

    def __post_init__(self):
        if not self.root_kind:
            object.__setattr__(self, "root_kind", self.kind)


_run_initiator: ContextVar[Optional[RunInitiator]] = ContextVar(
    "hermes_run_initiator", default=None)


@contextmanager
def run_initiator_guard(initiator: Optional[RunInitiator]) -> Iterator[None]:
    """Explicitly pin the initiator for the current context (run starters, tests)."""
    token = _run_initiator.set(initiator)
    try:
        yield
    finally:
        _run_initiator.reset(token)


def bind_run_initiator(initiator: RunInitiator):
    """Pin the initiator for the current context (run starters: cron scheduler, -q, ...).
    Returns an opaque token for unbind_run_initiator. Child threads inherit it via
    copy_context, which is what preserves root_kind across delegation hops."""
    return _run_initiator.set(initiator)


def unbind_run_initiator(token) -> None:
    _run_initiator.reset(token)


def _with_session_id(init: RunInitiator) -> RunInitiator:
    """Fill an empty id with the current session key (best effort)."""
    if init.id:
        return init
    try:
        from tools.approval_context import get_current_session_key
        ident = get_current_session_key()
    except Exception:
        ident = ""
    if not ident:
        return init
    return RunInitiator(kind=init.kind, id=ident, root_kind=init.root_kind or init.kind)


def resolve_run_initiator() -> RunInitiator:
    """The initiator of the current run. An explicit guard wins; otherwise derive from the
    unattended-context detectors (person when nothing unattended is detected)."""
    explicit = _run_initiator.get()
    if explicit is not None:
        return _with_session_id(explicit)
    try:
        from tools.read_only_guard import _detect_unattended_context
        context = _detect_unattended_context()
    except Exception:
        context = None
    if context is None:
        return RunInitiator(kind="person")
    try:
        from tools.approval_context import get_current_session_key
        ident = get_current_session_key()
    except Exception:
        ident = ""
    return _with_session_id(RunInitiator(kind=context, id=ident or "", root_kind=context))
