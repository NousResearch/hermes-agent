"""A uvicorn ``Server`` whose idle loop wakes once a second instead of ten times (#174046).

uvicorn polls ``should_exit`` every 0.1 s because anyone may set it: a signal handler, a watchdog
thread, the gateway's own stop. Here setting it wakes the loop, so the once-a-second ``on_tick`` (Date
header, notify callback, request limit) is the only timer left and a stop is seen at once.
"""

from __future__ import annotations

import asyncio
import signal
import sys
import threading
from typing import Callable, Optional

from uvicorn.server import Server

_TICK_S = 1.0  # on_tick refreshes the Date header, which has one-second resolution


class _IdleServer(Server):
    _wake: Optional[Callable[[], object]] = None

    @property
    def should_exit(self) -> bool:
        return self.__dict__["should_exit"]

    @should_exit.setter
    def should_exit(self, value: bool) -> None:
        self.__dict__["should_exit"] = value
        if value and (wake := self._wake) is not None:
            wake()

    async def main_loop(self) -> None:
        loop, stop = asyncio.get_running_loop(), asyncio.Event()
        # Threadsafe: the setter runs in signal handlers and watchdog threads. Published before the
        # first on_tick reads the flag, so a stop set in between is never missed.
        self._wake = lambda: loop.call_soon_threadsafe(stop.set)
        # A signal landing just before the loop sleeps would run its handler only after the tick. Any asyncio
        # handler makes the interpreter write every signal to the loop's own pipe, which ends that sleep.
        on_main = threading.current_thread() is threading.main_thread()
        if on_main:
            loop.add_signal_handler(signal.SIGURG, lambda: None)  # windows-footgun: ok — POSIX-only class
        try:
            while not await self.on_tick(0):  # 0: every call is uvicorn's once-a-second tick
                try:
                    async with asyncio.timeout(_TICK_S):
                        await stop.wait()
                except TimeoutError:
                    pass
        finally:
            self._wake = None
            if on_main:
                loop.remove_signal_handler(signal.SIGURG)  # windows-footgun: ok — POSIX-only class


def quiet_when_idle(server):
    """Give a stock uvicorn server the event-driven loop; any other server keeps its own.

    Not on Windows: a signal does not interrupt the selector there, so uvicorn's 0.1 s poll is what
    bounds Ctrl+C."""
    if type(server) is Server and sys.platform != "win32":
        server.__class__ = _IdleServer
    return server
