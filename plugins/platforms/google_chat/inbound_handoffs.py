"""Pub/Sub messages that ``GoogleChatAdapter`` has acked and that ``handle_message`` has not taken yet."""

import asyncio
import concurrent.futures
import logging
from typing import Any

logger = logging.getLogger("gateway.platforms.google_chat")

_STREAM_STOP_TIMEOUT = 10.0


class InboundHandoffs:
    """Handoffs from the Pub/Sub callback threads to the event loop. Pub/Sub never sends these messages again."""

    def __init__(self) -> None:
        self._running: set[concurrent.futures.Future] = set()

    def track(self, future: concurrent.futures.Future) -> None:
        self._running.add(future)
        future.add_done_callback(self._finished)

    def _finished(self, future: concurrent.futures.Future) -> None:
        self._running.discard(future)
        try:
            future.result()
        except Exception:
            logger.exception("[GoogleChat] Background inbound processing failed")

    async def finish(self, stream: Any) -> None:
        """Cancel the pull, then wait until ``handle_message`` has returned for every acked message.

        The pull future resolves only after running callbacks return (``await_callbacks_on_shutdown``),
        so no handoff can start after that.
        """
        if stream is not None:
            stream.cancel()
            await asyncio.to_thread(concurrent.futures.wait, [stream], _STREAM_STOP_TIMEOUT)
        if self._running:
            await asyncio.wait([asyncio.wrap_future(future) for future in list(self._running)])
