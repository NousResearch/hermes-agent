"""A turn may reserve a delivery owner before starting detached work."""

import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from persistence.authority.completion_ownership import AdmissionCompletion

ProcessSink = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class CompletionOwner:
    admission: AdmissionCompletion
    process: Callable[[str], AbstractContextManager[ProcessSink]]


@dataclass(frozen=True)
class ProcessCompletion:
    process_id: str
    sink: ProcessSink
    output_chars: int


current_owner: ContextVar[CompletionOwner | None] = ContextVar("completion_owner", default=None)
_owned_unit: ContextVar[str | None] = ContextVar("owned_delegation_unit", default=None)
_process_launch: ContextVar[ProcessCompletion | None] = ContextVar("process_completion_launch", default=None)


def new_process_id() -> str:
    return f"proc_{uuid.uuid4().hex[:12]}"


@contextmanager
def owner_scope(owner: CompletionOwner | None):
    token = current_owner.set(owner)
    try:
        yield
    finally:
        current_owner.reset(token)


@contextmanager
def child_scope(unit_id: str | None):
    """A child cannot register work against the parent's admission."""
    token = _owned_unit.set(unit_id)
    try:
        with owner_scope(None):
            yield
    finally:
        _owned_unit.reset(token)


def owns_unit(unit_id):
    return unit_id is not None and _owned_unit.get() == unit_id


@contextmanager
def process_launch_scope(reservation: ProcessCompletion):
    """Offer a reservation to one synchronous registry spawn."""
    token = _process_launch.set(reservation)
    try:
        yield
    finally:
        _process_launch.reset(token)


def take_process_completion():
    reservation = _process_launch.get()
    if reservation is not None:
        # The reader thread inherits this context, but must never inherit a new launch.
        _process_launch.set(None)
    return reservation
