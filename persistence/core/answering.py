"""Reads made to answer a waiting client: they take the token totals as committed, never waiting for queued ones.

Who answers is an identity, not something a context copy inherits: the task (or thread) that opened
``answering_client``, plus the work it awaits when that work was handed over here (``to_thread``,
``awaited_task``, ``store.aio``). Whatever else a request starts is another task or thread, so its reads wait
for exact totals. An awaited step nobody hands over waits too: slower, never wrong."""
from __future__ import annotations

import asyncio
import contextvars
import functools
import threading
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from contextlib import contextmanager
from typing import Any, ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _runner() -> object:
    """What runs this code: the asyncio task, else the thread (a worker's, or a bare loop callback's)."""
    try:
        return asyncio.current_task() or threading.current_thread()
    except RuntimeError:  # no loop runs in this thread
        return threading.current_thread()


class _Request:
    __slots__ = ("answering", "open")

    def __init__(self) -> None:
        self.open = True
        self.answering: set[object] = set()

    @contextmanager
    def answered_here(self) -> Iterator[None]:
        me = _runner()
        joined = me not in self.answering
        self.answering.add(me)
        try:
            yield
        finally:
            if joined:
                self.answering.discard(me)


_request: contextvars.ContextVar[_Request | None] = contextvars.ContextVar("answering_client", default=None)


def _answering() -> _Request | None:
    request = _request.get()
    return request if request is not None and request.open and _runner() in request.answering else None


def client_waiting() -> bool:
    return _answering() is not None


@contextmanager
def answering_client() -> Iterator[None]:
    """The store reads the running task or thread makes inside answer a client that is waiting. It ends with the
    request: an awaited step a cancelled request leaves running goes back to exact totals."""
    request = _Request()
    token = _request.set(request)
    try:
        with request.answered_here():
            yield
    finally:
        request.open = False
        _request.reset(token)


def answers_client(call: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """The coroutine function *call*, each call of it inside ``answering_client``."""
    @functools.wraps(call)
    async def answered(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with answering_client():
            return await call(*args, **kwargs)
    return answered


def handed_over(call: Callable[_P, _R]) -> Callable[_P, _R]:
    """*call* for a worker its caller awaits: when the caller answers a client, so does the worker while it runs
    *call*. Only awaited hops use it: ``to_thread`` below and ``store.aio``."""
    request = _answering()
    if request is None:
        return call

    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with request.answered_here():
            return call(*args, **kwargs)
    return run


async def to_thread(call: Callable[_P, _R], /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
    """``asyncio.to_thread``, with *call* answering the client its awaiting caller answers."""
    return await asyncio.to_thread(handed_over(call), *args, **kwargs)


def awaited_task(work: Coroutine[Any, Any, _R]) -> Coroutine[Any, Any, _R]:
    """*work*, to run as a task of its own that the caller awaits (a shielded commit, a shared build)."""
    request = _answering()
    if request is None:
        return work

    async def run() -> _R:
        with request.answered_here():
            return await work
    return run()
