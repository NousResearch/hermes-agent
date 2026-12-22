"""Running a turn's delivery tail and one-shot post-delivery callback.

``deliver_response_tail`` bounds the post-handler delivery pipeline (extraction,
auto-TTS, final text send, attachments) so a stalled transport or TTS call
cannot wedge the session guard or durable active-turn marker (#173195).

``run_post_delivery_callback`` is shared by the adapter task that delivered a
messaging reply (``_process_message_background``) and the session authority's
drain, which settles every turn no adapter task brackets (``session_ingress``).
"""
import asyncio
import contextlib
import inspect
import logging
import os
from typing import Any, Callable

logger = logging.getLogger("gateway.platforms.base")


class DeliveryTailTimeoutError(TimeoutError):
    """Raised when the post-agent delivery tail exceeds its timeout budget."""

    def __init__(self, message: str, *, ledger_owned: bool = False) -> None:
        super().__init__(message)
        self.ledger_owned = ledger_owned


def turn_run_generation(event: Any) -> int | None:
    """The run generation stamped on one turn's own event (``_hmwa_prepare_turn``; on authority routes
    ``session_ingress._hand_over_turn_marker`` hands it to the event of the lifecycle that sends the
    reply), or None. Per turn, unlike the adapter's session guard Event, which every turn running
    while one adapter task holds the guard shares."""
    generation = getattr(event, "_hermes_run_generation", None)
    return generation if isinstance(generation, int) and not isinstance(generation, bool) else None


async def run_post_delivery_callback(callback: Any, timeout: float) -> None:
    """Run *callback* (a no-op when None): bounded, errors swallowed, so a stuck or failing callback
    never holds up the session whose reply it follows."""
    if callable(callback):
        with contextlib.suppress(asyncio.TimeoutError, Exception):
            result = callback()
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=timeout)


async def deliver_response_tail(
    adapter: Any,
    event: Any,
    session_key: str,
    response: str,
    *,
    interrupt_event: asyncio.Event,
    final_thread_metadata: dict[str, Any],
    is_ephemeral_response: bool,
    ephemeral_ttl: int,
    voice_only: bool,
    cleanup: contextlib.ExitStack,
    record_delivery: Callable[[Any], None],
    timeout: float | None,
    tts_timeout: float | None = None,
) -> None:
    """Run the post-agent delivery tail under a single timeout budget.

    Auto-TTS runs under its own shorter sub-budget so a stalled voice synthesis
    or playback falls through to the text reply it accompanies (base_auto_tts.py:60)
    instead of consuming the tail budget and dropping the text.
    """
    delivery_attempted = False
    effective_timeout = timeout if (timeout is not None and timeout > 0) else None
    effective_tts_timeout = tts_timeout if (tts_timeout is not None and tts_timeout > 0) else None
    if effective_timeout is not None:
        half_tail = effective_timeout * 0.5
        effective_tts_timeout = (
            half_tail if effective_tts_timeout is None else min(effective_tts_timeout, half_tail)
        )

    def _track_delivery(result: Any) -> None:
        nonlocal delivery_attempted
        if result is not None:
            delivery_attempted = True
        record_delivery(result)

    async def _run_auto_tts(text_content: str, media_files: list[Any]) -> tuple[list[str], bool]:
        tts_paths: list[str] = []
        tts_requested_path: str | None = None
        tts_caption_delivered = False
        if not adapter._wants_auto_tts(event, session_key, interrupt_event, text_content, media_files):
            return tts_paths, tts_caption_delivered
        try:
            async def _synthesize_and_play() -> None:
                nonlocal tts_paths, tts_requested_path, tts_caption_delivered
                tts_paths, tts_requested_path = await adapter._synthesize_auto_tts(text_content, event.source)
                for tts_index, tts_path in enumerate(tts_paths):
                    tts_caption_delivered |= await adapter._play_tts_file(
                        event, text_content, tts_path, tts_index == 0, final_thread_metadata, _track_delivery)

            await asyncio.wait_for(_synthesize_and_play(), timeout=effective_tts_timeout)
        except TimeoutError:
            logger.warning(
                "[%s] auto_tts_timeout: auto-TTS for session %s exceeded %.1fs; falling back to text delivery",
                adapter.name, session_key, effective_tts_timeout,
            )
        finally:
            for tts_path in tts_paths:
                with contextlib.suppress(OSError):
                    os.remove(tts_path)
            if not tts_paths and tts_requested_path is not None:
                with contextlib.suppress(OSError):
                    os.remove(tts_requested_path)
        return tts_paths, tts_caption_delivered

    async def _run_tail() -> None:
        extracted = await adapter._extract_response_content(
            response, event, session_key, is_ephemeral_response=is_ephemeral_response, cleanup=cleanup)
        text_content, media_files = extracted.text_content, extracted.media_files
        tts_paths, tts_caption_delivered = await _run_auto_tts(text_content, media_files)
        # Suspend the typing refresh before the first delivery attempt (#117300).
        if (text_content or extracted.images or extracted.media_files or extracted.local_files
                or tts_paths or tts_caption_delivered):
            adapter.pause_typing_for_chat(event.source.chat_id)
        if text_content and not tts_caption_delivered and not voice_only:
            await adapter._send_final_text(
                event, session_key, text_content, final_thread_metadata,
                is_ephemeral_response, ephemeral_ttl, _track_delivery)
        await adapter._deliver_attachments(
            event, extracted, final_thread_metadata,
            anything_sent=delivery_attempted or tts_caption_delivered or voice_only,
            record_delivery=_track_delivery)

    event._delivery_ledger_settled_error = False
    try:
        await asyncio.wait_for(_run_tail(), timeout=effective_timeout)
    except TimeoutError as exc:
        ledger_owned = bool(getattr(event, "_delivery_ledger_settled_error", False))
        event._delivery_ledger_settled_error = False
        raise DeliveryTailTimeoutError(
            f"delivery tail for session {session_key} exceeded {effective_timeout:.1f}s",
            ledger_owned=ledger_owned,
        ) from exc
