"""Background work owned by one activation. Synchronous setup has no running event loop."""

import asyncio
import logging
import threading
from collections.abc import Coroutine


class SetupTasks:
    def __init__(self, plugin_id: str) -> None:
        self._name = f"plugin:{plugin_id}"
        self._loop: asyncio.AbstractEventLoop | None = None
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._tasks: set[asyncio.Task[object]] = set()

    def _run(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    def _start(self, coro: Coroutine[object, object, object], name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[object]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (failure := task.exception()) is not None:
            logging.getLogger(__name__).error("%s failed", task.get_name(), exc_info=failure)

    def spawn(self, coro: Coroutine[object, object, object], name: str | None) -> None:
        from agent.memory_provider import spawn_context_thread

        if not asyncio.iscoroutine(coro):
            raise TypeError("spawn expects a coroutine")
        with self._lock:
            if self._closed:
                coro.close()
                raise RuntimeError("Plugin is unloaded")
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._worker = spawn_context_thread(self._run, name=self._name, args=(self._loop,))
                self._worker.start()
            self._loop.call_soon_threadsafe(self._start, coro, name or self._name)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._loop.stop)
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=2)
