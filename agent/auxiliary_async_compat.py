"""Async compatibility for synchronous auxiliary chat clients.

Stream owners must expose a synchronous ``close()`` method. Cleanup runs it off-loop; an awaitable
returned by ``close()`` is closed without awaiting it, so asynchronous close methods are unsupported.
"""

import asyncio
import inspect
import threading
from contextlib import suppress
from typing import Any, Callable


async def _async_iter_from_sync(chunks: Any) -> Any:
    """Consume a synchronous stream off-loop while exposing async iteration.

    Cancelling the consumer cannot stop a blocking ``iter()`` or ``next()`` already running in a
    worker. Cleanup requests closure and returns immediately; the active worker closes the stream
    once its operation finishes. The lock protects only lifecycle flags, never stream I/O.
    """
    exhausted = object()
    stream_lock = threading.Lock()
    stream_state: dict[str, Any] = {
        "iterator": None,
        "close": None,
        "initializing": True,
        "reading": False,
        "close_requested": False,
        "closed": False,
    }

    def close_synchronously(close_fn: Callable[[], Any]) -> None:
        result = close_fn()
        if inspect.isawaitable(result):
            # Do not leak an un-awaited coroutine warning; asynchronous close is not supported.
            discard = getattr(result, "close", None)
            if callable(discard):
                discard()

    def finish_worker(active_flag: str) -> None:
        with stream_lock:
            stream_state[active_flag] = False
            close_fn = None
            if (stream_state["close_requested"] and not stream_state["closed"]
                    and not stream_state["reading"] and not stream_state["initializing"]):
                stream_state["closed"] = True
                close_fn = stream_state["close"]
        if callable(close_fn):
            with suppress(Exception):
                close_synchronously(close_fn)

    def initialize_stream() -> Any:
        try:
            owner_close = getattr(chunks, "close", None)
            with stream_lock:
                if callable(owner_close):
                    stream_state["close"] = owner_close
                if stream_state["close_requested"] or stream_state["closed"]:
                    return exhausted
            iterator = iter(chunks)
            iterator_close = getattr(iterator, "close", None)
            with stream_lock:
                stream_state["iterator"] = iterator
                if stream_state["close"] is None and callable(iterator_close):
                    stream_state["close"] = iterator_close
            return iterator
        finally:
            finish_worker("initializing")

    def next_chunk() -> Any:
        with stream_lock:
            if stream_state["close_requested"] or stream_state["closed"]:
                return exhausted
            iterator = stream_state["iterator"]
            stream_state["reading"] = True
        try:
            try:
                return next(iterator)
            except StopIteration:
                return exhausted
        finally:
            finish_worker("reading")

    def request_close_if_idle() -> Callable[[], Any] | None:
        with stream_lock:
            stream_state["close_requested"] = True
            if stream_state["initializing"] or stream_state["reading"] or stream_state["closed"]:
                return None
            stream_state["closed"] = True
            return stream_state["close"]

    initialization = asyncio.create_task(asyncio.to_thread(initialize_stream))
    # If the consumer is cancelled while iter() is blocked, nobody awaits
    # ``initialization`` any more; retrieve a later failure so asyncio does not
    # log "Task exception was never retrieved" at garbage collection.
    initialization.add_done_callback(lambda task: task.cancelled() or task.exception())
    try:
        await asyncio.shield(initialization)
        while (chunk := await asyncio.to_thread(next_chunk)) is not exhausted:
            yield chunk
    finally:
        close_fn = request_close_if_idle()
        if callable(close_fn):
            with suppress(Exception):
                # Claim closed before awaiting so a second cancellation cannot schedule a duplicate.
                await asyncio.to_thread(close_synchronously, close_fn)


async def _acreate_compat(create: Callable[..., Any], request: dict[str, Any]) -> Any:
    """Offload a synchronous chat create, await its wrapper result, and adapt sync streams.

    ACP and other native chat facades can return a completed response even when asked to stream;
    convert that response through the same bridge used by the synchronous ACP client.
    """
    response = await asyncio.to_thread(create, **request)
    if inspect.isawaitable(response):
        response = await response
    if not request.get("stream") or hasattr(response, "__aiter__"):
        return response
    if hasattr(response, "choices"):
        from agent.acp_openai_bridge import completion_to_stream_chunks

        response = await asyncio.to_thread(completion_to_stream_chunks, response)
    return _async_iter_from_sync(response)


class _AsyncCompletionsProxy:
    """Proxy completions metadata while making only ``create`` awaitable."""

    def __init__(self, sync_completions: Any):
        self._sync_completions = sync_completions

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._sync_completions, name)

    async def create(self, **kwargs: Any) -> Any:
        return await _acreate_compat(self._sync_completions.create, kwargs)


class _AsyncChatProxy:
    """Proxy chat attributes and replace its completions node with an async facade."""

    def __init__(self, sync_chat: Any):
        self._sync_chat = sync_chat
        self.completions = _AsyncCompletionsProxy(sync_chat.completions)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._sync_chat, name)


class _AsyncClientProxy:
    """Proxy client metadata; the generic base leaves returned sync streams synchronous."""

    def __init__(self, sync_client: Any):
        self._sync_client = sync_client
        self.chat = _AsyncChatProxy(sync_client.chat)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._sync_client, name)


def async_client_for_opted_out_sync_client(sync_client: Any) -> Any:
    """Adapt a marked sync client without mutating it or rebuilding its native transport."""
    completions = getattr(getattr(sync_client, "chat", None), "completions", None)
    create = getattr(completions, "create", None)
    return sync_client if not callable(create) or inspect.iscoroutinefunction(create) else _AsyncClientProxy(sync_client)
