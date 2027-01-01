"""How ``GoogleChatAdapter`` hands Google's events to the loop, and stops taking them when the gateway drains."""

import asyncio
import contextlib
import contextvars
import logging
from typing import Any

logger = logging.getLogger("plugins.platforms.google_chat.adapter")


class GoogleChatInboundMixin:
    # Supplied by ``GoogleChatAdapter``.
    _loop: Any
    _loop_accepts_callbacks: Any
    _scope_ctx: Any
    _streaming_pull_future: Any
    _inbound_dispatches: set[Any]
    _log_background_failure: Any

    async def stop_inbound(self) -> None:
        """Gateway drain: stop taking events while the message handler is still installed (#180050).

        A Pub/Sub message is acknowledged as it is handed to the loop, so one taken after the handler
        is withdrawn is dropped and never redelivered. From here on a new one is nacked (HTTP events:
        answered 503) and Google delivers it again after the restart. The wait lets what was already
        taken reach the handler, for example while its attachment downloads. The Chat API (egress)
        stays usable.
        """
        self._shutting_down = True
        if (pull := self._streaming_pull_future) is not None:
            pull.cancel()
            with contextlib.suppress(Exception):  # why the stream ended is the supervisor's to report
                await asyncio.to_thread(pull.result)  # returns once running callbacks have finished
        if taken := [asyncio.wrap_future(f) if not asyncio.isfuture(f) else f for f in list(self._inbound_dispatches)]:
            await asyncio.wait(taken)  # never cancels them, unlike gather, when the drain's bound ends this wait

    @contextlib.contextmanager
    def _taking_http_event(self) -> Any:
        task = asyncio.current_task()
        self._inbound_dispatches.add(task)
        try:
            yield
        finally:
            self._inbound_dispatches.discard(task)

    def _submit_on_loop(self, coro: Any) -> None:
        """Schedule a coroutine on the adapter loop from a Pub/Sub callback thread."""
        if not self._loop_accepts_callbacks(loop := self._loop):
            # Shutdown race: safe to drop, Pub/Sub redelivers on next reconnect.
            logger.warning("[GoogleChat] Loop not accepting callbacks; dropping event")
            return
        try:
            from agent.async_utils import safe_schedule_threadsafe
            # run_coroutine_threadsafe copies the CALLING thread's context onto the loop task; from the
            # gRPC callback thread that is empty. Run the scheduling inside the adapter's connect-time
            # scope so the task (and every to_thread/create_task under it) carries the profile.
            ctx = self._scope_ctx.copy() if self._scope_ctx is not None else contextvars.copy_context()
            future = ctx.run(
                safe_schedule_threadsafe, coro, loop, logger=logger,
                log_message="[GoogleChat] Failed to schedule background callback", log_level=logging.WARNING,
            )
        except RuntimeError:
            logger.warning("[GoogleChat] Loop closed between check and submit")
            return
        if future is not None:
            self._inbound_dispatches.add(future)
            future.add_done_callback(self._inbound_dispatches.discard)
            future.add_done_callback(self._log_background_failure)
