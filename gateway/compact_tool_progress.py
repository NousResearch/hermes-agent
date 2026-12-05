"""One editable progress message for a turn's live and settled tool activity."""

from __future__ import annotations

import asyncio
import logging
import queue
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field

from agent.display import get_tool_verb
from agent.i18n import t
from agent.redact import redact_for_egress

logger = logging.getLogger(__name__)

_MAX_DETAILS = 10
_INITIAL_DELAY = 8
_REFRESH_SECONDS = 15
_EDIT_INTERVAL = 2
_SEND_TIMEOUT = 4
_MAX_TERMINAL_RETRY_WAIT = 300


def turn_outcome(result: dict) -> str:
    if result.get("failed") or result.get("partial"):
        return "incomplete"
    if result.get("interrupted") or result.get("completed") is False:
        return "stopped"
    return "complete"


def _duration(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}:{seconds:02d}"


@dataclass
class ToolActivity:
    count: int = 0
    active: dict[str, tuple[str, int]] = field(default_factory=dict)
    details: deque[str] = field(default_factory=lambda: deque(maxlen=_MAX_DETAILS))

    def drain(self, events: queue.Queue) -> None:
        while True:
            try:
                event = events.get_nowait()
            except queue.Empty:
                return
            # Forwarded assistant prose can still enqueue a bubble reset. It does not split this card.
            if not (isinstance(event, tuple) and len(event) == 3):
                continue
            kind, tool, preview = event
            if kind == "tool.started":
                label = (t("gateway.progress.compact_terminal") if tool == "terminal"
                         else get_tool_verb(tool) or tool)
                _, running = self.active.pop(tool, ("", 0))
                self.active[tool] = (label, running + 1)
                self.count += 1
                detail = " ".join(redact_for_egress(preview, urls=True).split())
                if detail:
                    if len(detail) > 96:
                        detail = detail[:95].rstrip() + "…"
                    label += f" · {detail}"
                self.details.append(label)
            elif kind == "tool.completed" and tool in self.active:
                label, running = self.active[tool]
                if running > 1:
                    self.active[tool] = (label, running - 1)
                else:
                    del self.active[tool]

    def current_label(self) -> str:
        if self.active:
            return next(reversed(self.active.values()))[0]
        return t("gateway.progress.compact_working")

    def summary(self, outcome: str, seconds: int) -> tuple[str, list[str]]:
        title = t(f"gateway.progress.compact_{outcome}", elapsed=_duration(seconds), count=self.count)
        lines = list(self.details)
        if earlier := self.count - len(lines):
            lines.insert(0, t("gateway.progress.compact_earlier", count=earlier))
        return title, lines


async def _wait_for_terminal_retry(delay: float) -> None:
    await asyncio.sleep(delay)


async def _edit_terminal_status(adapter, chat_id, message_id, text, metadata):
    return await asyncio.wait_for(
        adapter.edit_message(chat_id, message_id, text, finalize=True, metadata=metadata),
        _SEND_TIMEOUT,
    )


async def _retry_terminal_status(adapter, chat_id, message_id, text, metadata, delay: float) -> None:
    try:
        await _wait_for_terminal_retry(delay)
        result = await _edit_terminal_status(adapter, chat_id, message_id, text, metadata)
        if not result.success:
            logger.debug("Compact tool progress deferred final edit was rejected")
    except Exception:
        logger.debug("Compact tool progress deferred final edit failed", exc_info=True)


async def send_compact_progress(
    ctx, adapter, interrupted, *, show_waiting: bool = True,
    retain_task: Callable[[asyncio.Task], object] | None = None,
) -> None:
    """Own one progress bubble. Finish in place, including when a turn cancels this sender."""
    activity = ToolActivity()
    started = time.monotonic()
    next_edit = 0.0
    flood_until = 0.0
    shown = None
    first_send = None
    message_id = None
    chat_id = ctx.source.chat_id
    metadata = ctx._progress_metadata

    try:
        while ctx._run_still_current() and not interrupted():
            activity.drain(ctx.progress_queue)
            now = time.monotonic()
            elapsed = int(now - started)
            label = activity.current_label()
            frame = (label, elapsed // _REFRESH_SECONDS)
            should_show = activity.count or (show_waiting and elapsed >= _INITIAL_DELAY)
            if should_show and now >= next_edit and frame != shown:
                text = f"⏳ {label} · {_duration(elapsed)}"
                if message_id is None:
                    first_send = asyncio.create_task(asyncio.wait_for(
                        adapter.send(chat_id, text, reply_to=ctx._progress_reply_to, metadata=metadata),
                        _SEND_TIMEOUT,
                    ))
                    result = await asyncio.shield(first_send)
                    if not result.success or not result.message_id:
                        return  # A timeout can be ambiguous. Never create a second progress message.
                    message_id = str(result.message_id)
                else:
                    result = await asyncio.wait_for(
                        adapter.edit_message(chat_id, message_id, text, metadata=metadata), _SEND_TIMEOUT,
                    )
                next_edit = time.monotonic() + _EDIT_INTERVAL
                raw = result.raw_response
                if result.success and not (isinstance(raw, dict) and raw.get("skipped")):
                    shown = frame
                elif retry := getattr(result, "retry_after", None):
                    flood_until = time.monotonic() + float(retry)
                    next_edit += float(retry)
            await asyncio.sleep(0.3)
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.debug("Compact tool progress send failed", exc_info=True)
    finally:
        if message_id is None and first_send is not None:
            with suppress(Exception):
                result = await asyncio.shield(first_send)
                if result.success and result.message_id:
                    message_id = str(result.message_id)
        if message_id is not None:
            activity.drain(ctx.progress_queue)
            try:
                title, steps = activity.summary(ctx.compact_progress_outcome, int(time.monotonic() - started))
                final_text = adapter.format_compact_progress_summary(title, steps)
                delay = max(0.0, flood_until - time.monotonic())
                if not delay:
                    result = await _edit_terminal_status(adapter, chat_id, message_id, final_text, metadata)
                    if not result.success:
                        delay = float(getattr(result, "retry_after", None) or 0)
                        if not delay:
                            logger.debug("Compact tool progress final edit was rejected")
                # Turn cleanup awaits this sender. A server wait belongs to the gateway's
                # background tasks, not the final reply, and must never create another bubble.
                if retain_task is not None and 0 < delay <= _MAX_TERMINAL_RETRY_WAIT:
                    retain_task(asyncio.create_task(
                        _retry_terminal_status(adapter, chat_id, message_id, final_text, metadata, delay)
                    ))
            except Exception:
                logger.debug("Compact tool progress final edit failed", exc_info=True)
