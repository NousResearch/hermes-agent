"""Live reasoning streaming for messaging platforms (Telegram).

When ``display show_reasoning`` is ON for a messaging platform, the agent's
reasoning deltas are streamed progressively into a SEPARATE platform message
(sent once, then edited every ~1.5 s to avoid Telegram flood limits), and the
final answer is delivered afterwards as its own message.

The streamer is fed from the agent's sync worker thread via ``on_reasoning``
(thread-safe); the actual platform I/O runs on the gateway's asyncio loop.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from typing import Any, Callable, Optional

from gateway.platforms.base import fit_prefix, utf16_len
from gateway.display_config import resolve_display_setting

logger = logging.getLogger("gateway.reasoning_stream")

# Seconds between platform edits. Telegram rate-limits editMessageText per chat;
# 1.5 s is safely under the limit while still feeling live.
DEFAULT_REASONING_EDIT_INTERVAL = 1.5
# Stay under Telegram's 4096 UTF-16 codeunit message cap (header + fence + tail).
MAX_REASONING_DISPLAY_CHARS = 3600


class ReasoningStreamer:
    """Accumulates reasoning deltas and edits one platform message, rate-limited.

    Usage::

        streamer = ReasoningStreamer(adapter, chat_id, metadata=..., run_still_current=...)
        agent.reasoning_callback = streamer.on_reasoning
        streamer.start(asyncio.get_running_loop())
        ...  # agent runs, deltas flow in
        streamer.finish()          # from the agent worker thread
        await streamer.wait()      # final flush on the gateway loop
    """

    def __init__(
        self,
        adapter: Any,
        chat_id: str,
        metadata: Optional[dict] = None,
        run_still_current: Optional[Callable[[], bool]] = None,
        edit_interval: float = DEFAULT_REASONING_EDIT_INTERVAL,
        status_key: Optional[str] = None,
    ):
        self.adapter = adapter
        self.chat_id = str(chat_id)
        self.metadata = metadata
        self._run_still_current = run_still_current or (lambda: True)
        self.edit_interval = max(0.5, float(edit_interval))
        self.status_key = status_key or f"reasoning_{id(self):x}"
        self._lock = threading.Lock()
        self._buffer = ""
        self._truncated = False
        self._dirty = False
        self._done = False
        self._task: Optional[asyncio.Task] = None
        # Set True once at least one frame was ACKed by the platform.
        self.streamed_any = False

    # ── agent worker thread ─────────────────────────────────────────────

    def on_reasoning(self, text: str) -> None:
        """Thread-safe: append a reasoning delta."""
        if not text:
            return
        with self._lock:
            if self._done:
                return
            self._truncated |= len(self._buffer) + len(text) > MAX_REASONING_DISPLAY_CHARS
            self._buffer = (self._buffer + text[-MAX_REASONING_DISPLAY_CHARS:])[-MAX_REASONING_DISPLAY_CHARS:]
            self._dirty = True

    def finish(self) -> None:
        """Thread-safe: signal the turn ended; one final flush is queued."""
        with self._lock:
            self._done = True
            self._dirty = True

    # ── gateway event loop ──────────────────────────────────────────────

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._task = loop.create_task(self._run(), name=f"reasoning-stream-{self.status_key}")

    async def wait(self, timeout: float = 5.0) -> bool:
        """Return whether Telegram acknowledged the last reasoning frame."""
        if self._task is None:
            return False
        try:
            return await asyncio.wait_for(self._task, timeout=timeout)
        except asyncio.TimeoutError:
            return False
        except Exception:
            logger.debug("reasoning streamer task error", exc_info=True)
            return False

    async def cancel(self) -> None:
        """Stop delivering deltas after the gateway turn exits."""
        self.finish()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self) -> bool:
        last_edit = 0.0
        delivered_frame = ""
        while True:
            await asyncio.sleep(0.15)
            now = time.monotonic()
            with self._lock:
                done = self._done
                # Keep pending deltas dirty until the rate limit permits a flush.
                if not done and (not self._dirty or (now - last_edit) < self.edit_interval):
                    continue
                self._dirty = False
                text, truncated = self._buffer, self._truncated
            if not self._run_still_current():
                return False
            frame = self._render(text, truncated) if text.strip() else ""
            if frame and frame != delivered_frame:
                last_edit = now
                if await self._push(frame):
                    delivered_frame = frame
            if done:
                return bool(frame) and delivered_frame == frame

    async def _push(self, content: str) -> bool:
        try:
            result = await self.adapter.send_or_update_status(
                self.chat_id, self.status_key, content, metadata=self.metadata
            )
            if getattr(result, "success", False):
                self.streamed_any = True
                return True
        except Exception:
            logger.debug("reasoning stream push failed", exc_info=True)
        return False

    def _render(self, text: str, truncated: bool = False) -> str:
        from agent.i18n import t
        from gateway.stream_consumer_fences import escape_code_fences_for_display

        text = text.strip()
        formatter = getattr(self.adapter, "format_message", None)

        def render(tail: str) -> str:
            display = escape_code_fences_for_display(tail)
            if truncated or tail != text:
                display = "…\n" + display
            return t("gateway.reasoning.block", reasoning=display, response="").rstrip()

        def measure(reversed_tail: str) -> int:
            content = render(reversed_tail[::-1])
            return utf16_len(formatter(content) if formatter else content)

        # Fit the newest text, including UTF-16 and Markdown escaping overhead.
        tail = fit_prefix(text[::-1], MAX_REASONING_DISPLAY_CHARS, measure, suffix="")[::-1]
        return render(tail)


def reasoning_streaming_supported(adapter: Any) -> bool:
    """True when the adapter can maintain one editable status bubble."""
    return callable(getattr(adapter, "send_or_update_status", None))


def resolve_reasoning_edit_interval(user_config: Any, platform_key: str) -> float:
    """``display.platforms.<plat>.reasoning_stream_interval`` → global → default."""
    value = resolve_display_setting(user_config, platform_key, "reasoning_stream_interval", None)
    try:
        interval = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_REASONING_EDIT_INTERVAL
    return interval if math.isfinite(interval) and interval > 0 else DEFAULT_REASONING_EDIT_INTERVAL
