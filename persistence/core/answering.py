"""Reads made to answer a waiting client: they take the token totals as committed, never waiting for queued ones."""
from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager


class _Request:
    __slots__ = ("open",)

    def __init__(self) -> None:
        self.open = True


_request: contextvars.ContextVar[_Request | None] = contextvars.ContextVar("answering_client", default=None)


@contextmanager
def answering_client() -> Iterator[None]:
    """Every store read made inside, on this thread or in a worker it awaits (``asyncio.to_thread`` and
    ``store.aio`` copy the context), answers a client that is waiting. Work the request starts and leaves
    running copies the context too, so the mark ends with the request, not with the copy."""
    request = _Request()
    token = _request.set(request)
    try:
        yield
    finally:
        request.open = False
        _request.reset(token)


def client_waiting() -> bool:
    request = _request.get()
    return request is not None and request.open
