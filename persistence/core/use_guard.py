"""A check that travels with everything a caller takes from a store handle.

Callers keep repositories, bound methods, the awaitable view and half-read iterators longer than the activity that took them. Where a host resolves each activity's store, the assembly hands these out wrapped: every verb call, every awaited result as it is awaited, every row of a stream, every entered block and every use of what a block yields runs ``check`` first, and ``check`` raises when the current activity may not use the handle. Leaving a block and closing a stream are never checked, so a refused caller can still release what it holds. A check here comes before the backend's own transaction, not inside it: a backend shared by several stores verifies its caller again there.
"""

from __future__ import annotations

import collections.abc
import contextlib
import functools
import inspect
from typing import Any, Callable, Iterator, Optional

from .aio import declared_return, repository_protocols

__all__ = ["GuardedRepository", "guarded_attribute"]

Check = Callable[[], None]


def guarded_attribute(name: str, value: Any, check: Check) -> Any:
    """``value``, the store handle's attribute ``name``, with ``check`` before each use of it; a plain fact (the capabilities) as it is."""
    if name == "aio":
        return _GuardedAio(value, check)
    protocol = repository_protocols().get(name)
    if getattr(protocol, "_is_protocol", False):
        return GuardedRepository(value, check, protocol)
    return _guarded_call(value, check) if callable(value) else value


class GuardedRepository:
    """One repository, physical admin handle or object a block yielded, whose public verbs run ``check`` first; it has no private attributes to reach the unchecked one by."""

    __slots__ = ("__check", "__protocol", "__target")

    def __init__(self, target: Any, check: Check, protocol: Optional[type] = None) -> None:
        self.__target = target
        self.__check = check
        self.__protocol = protocol

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        value = getattr(self.__target, name)
        if not callable(value):
            self.__check()  # a verb checks when it is called
            return value
        returns = declared_return(self.__protocol, name) if self.__protocol is not None else None
        return _guarded_call(value, self.__check, returns)


class _GuardedCallable(GuardedRepository):
    """An object that is itself called, such as the check a read snapshot yields: its call and its public attributes run ``check`` first."""

    __slots__ = ("__call",)

    def __init__(self, target: Callable[..., Any], check: Check) -> None:
        super().__init__(target, check)
        self.__call = _guarded_call(target, check)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.__call(*args, **kwargs)


class _GuardedAio:
    """The awaitable view: ``call`` and each repository's awaitable form, checked."""

    __slots__ = ("__check", "__target")

    def __init__(self, target: Any, check: Check) -> None:
        self.__target = target
        self.__check = check

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        value = getattr(self.__target, name)
        return _guarded_call(value, self.__check) if name == "call" else GuardedRepository(value, self.__check)


def _guarded_call(verb: Callable[..., Any], check: Check, returns: Any = None) -> Callable[..., Any]:
    @functools.wraps(verb)
    def call(*args: Any, **kwargs: Any) -> Any:
        check()
        result = verb(*args, **kwargs)
        if inspect.isawaitable(result):
            return _awaited(result, check)
        if returns is contextlib.AbstractContextManager:
            return _entered(result, check)
        if isinstance(result, collections.abc.Iterator):
            return _GuardedRows(result, check)
        return result

    return call


async def _awaited(result: Any, check: Check) -> Any:
    try:
        check()
    except BaseException:
        if inspect.iscoroutine(result):
            result.close()  # it never runs; closed, it does not warn that nobody awaited it
        raise
    return await result


@contextlib.contextmanager
def _entered(block: Any, check: Check) -> Iterator[Any]:
    check()
    with block as value:
        yield _GuardedCallable(value, check) if callable(value) else GuardedRepository(value, check)


class _GuardedRows:
    """A stream of rows, checked before each one."""

    __slots__ = ("__check", "__rows")

    def __init__(self, rows: Iterator[Any], check: Check) -> None:
        self.__rows = rows
        self.__check = check

    def __iter__(self) -> _GuardedRows:
        return self

    def __next__(self) -> Any:
        self.__check()
        return next(self.__rows)

    def close(self) -> None:
        """End the stream, as a generator's ``close`` does."""
        close = getattr(self.__rows, "close", None)
        if close is not None:
            close()
