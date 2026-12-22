"""Reads made to answer a waiting client: they take the token totals as committed, never waiting for queued ones."""
from __future__ import annotations

import contextvars
import functools
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


class _Request:
    __slots__ = ("open",)

    def __init__(self) -> None:
        self.open = True


_request: contextvars.ContextVar[_Request | None] = contextvars.ContextVar("answering_client", default=None)


@contextmanager
def answering_client() -> Iterator[None]:
    """Every store read made inside, on this thread or in a worker it awaits (``asyncio.to_thread`` and
    ``store.aio`` copy the context), answers a client that is waiting. Work the request starts without
    awaiting it is started through ``detached``. The mark ends with the request, not with a copy of it: an
    awaited task a cancelled request leaves behind goes back to exact totals."""
    request = _Request()
    token = _request.set(request)
    try:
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


def detached(start: Callable[_P, _R]) -> Callable[_P, _R]:
    """*start* (``asyncio.create_task``, a scheduler), so that what it starts does not answer the waiting
    client: only this mark is dropped from the context it copies; profile, secrets and the rest carry over."""
    @functools.wraps(start)
    def started(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        token = _request.set(None)
        try:
            return start(*args, **kwargs)
        finally:
            _request.reset(token)
    return started


def client_waiting() -> bool:
    request = _request.get()
    return request is not None and request.open
