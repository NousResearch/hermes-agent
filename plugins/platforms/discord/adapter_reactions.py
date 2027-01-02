"""Discord processing reactions: 👀 while a message is handled, then ✅ or ❌ by its outcome."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from gateway.platforms.event import MessageEvent, ProcessingOutcome

logger = logging.getLogger(__name__)


def _turn_message_id(event: MessageEvent) -> str:
    return str(getattr(getattr(event, "raw_message", None), "id", "") or getattr(event, "message_id", "") or "")


class DiscordReactionsMixin:
    name: str
    _client: Any
    _extra_or_env_flag: Any
    _resolve_channel: Any
    _record_discord_processing_start: Any
    _record_discord_processing_complete: Any
    _background_tasks: set

    def _turn_claims(self) -> dict[str, tuple[MessageEvent, asyncio.AbstractEventLoop]]:
        """message id → (the turn handling it, its loop); a re-dispatch of the message replaces it."""
        return self.__dict__.setdefault("_discord_turn_claims", {})

    def _start_writes(self) -> dict[str, asyncio.Future]:
        """message id → its latest in-flight 'processing' write. A closed turn orphans that write in
        its worker thread; later writes for the message wait on it so it cannot land after them."""
        return self.__dict__.setdefault("_discord_start_writes", {})

    async def _after_start_write(self, message_id: str) -> None:
        if (pending := self._start_writes().get(message_id)) is not None:
            await asyncio.wait({pending})

    async def _add_reaction(self, message: Any, emoji: str) -> bool:
        """Add an emoji reaction to a Discord message."""
        if not message or not hasattr(message, "add_reaction"):
            return False
        try:
            await message.add_reaction(emoji)
            return True
        except Exception as e:
            logger.debug("[%s] add_reaction failed (%s): %s", self.name, emoji, e)
            return False

    async def _remove_reaction(self, message: Any, emoji: str) -> bool:
        """Remove the bot's own emoji reaction from a Discord message."""
        if not message or not hasattr(message, "remove_reaction") or not self._client or not self._client.user:
            return False
        try:
            await message.remove_reaction(emoji, self._client.user)
            return True
        except Exception as e:
            logger.debug("[%s] remove_reaction failed (%s): %s", self.name, emoji, e)
            return False

    def _reactions_enabled(self) -> bool:
        """Reactions enabled via ``extra.reactions`` (YAML, per profile) or ``DISCORD_REACTIONS``."""
        return self._extra_or_env_flag("reactions", "DISCORD_REACTIONS", "true", truthy=False)

    async def _reaction_target(self, event: MessageEvent) -> Any:
        """The message to react to: the live one, or a partial message built from the event's ids when
        it has none (a queued message restored from the session queue), best effort."""
        message = event.raw_message
        if message is not None or not self._client:
            return message
        source = event.source
        # An auto-thread's starter message lives in the parent channel, not in the thread.
        channel_id = source.parent_chat_id if source.auto_thread_created else source.chat_id
        try:
            channel = await self._resolve_channel(channel_id)
            return channel.get_partial_message(int(event.message_id))
        except Exception:
            logger.debug("[%s] No reaction target for message %s", self.name, event.message_id, exc_info=True)
            return None

    async def on_processing_start(self, event: MessageEvent) -> None:
        """Add an in-progress reaction and record durable handling state."""
        if message_id := _turn_message_id(event):
            self._turn_claims()[message_id] = (event, asyncio.get_running_loop())
        acked = False
        if self._reactions_enabled():
            message = await self._reaction_target(event)
            if hasattr(message, "add_reaction"):
                acked = await self._add_reaction(message, "👀")
        writes, prior = self._start_writes(), self._start_writes().get(message_id)

        async def _write() -> None:
            if prior is not None:
                await asyncio.wait({prior})
            await asyncio.to_thread(self._record_discord_processing_start, event, emoji_ack=acked)
        write = asyncio.ensure_future(_write())
        if message_id:
            writes[message_id] = write
            write.add_done_callback(lambda done: writes.get(message_id) is done and writes.pop(message_id, None))
        # Cancelling the await cannot stop the DB thread. Keep its completion visible to later writes.
        await asyncio.shield(write)

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        """Swap the in-progress reaction for final reaction and durable state."""
        claims = self._turn_claims()
        if claims.get(message_id := _turn_message_id(event), (None,))[0] is event:
            claims.pop(message_id, None)
        await self._after_start_write(message_id)
        await asyncio.to_thread(self._record_discord_processing_complete, event, outcome)
        if not self._reactions_enabled():
            return
        message = await self._reaction_target(event)
        if hasattr(message, "add_reaction"):
            await self._remove_reaction(message, "👀")
            if outcome == ProcessingOutcome.SUCCESS:
                await self._add_reaction(message, "✅")
            elif outcome == ProcessingOutcome.FAILURE:
                await self._add_reaction(message, "❌")

    def on_processing_abandoned(self, event: MessageEvent) -> None:
        """Finalizer-safe (any thread, no IO): the turn's loop records the failure off-loop so
        backfill re-offers the message at once, unless a newer turn has claimed it since."""
        claims = self._turn_claims()
        claim = claims.get(message_id := _turn_message_id(event))
        if claim is None or claim[0] is not event:
            return
        claims.pop(message_id, None)
        if not claim[1].is_closed():
            with contextlib.suppress(RuntimeError):  # the loop may close after the check
                claim[1].call_soon_threadsafe(self._record_abandoned_turn, event)

    def _record_abandoned_turn(self, event: MessageEvent) -> None:
        if _turn_message_id(event) in self._turn_claims():
            return  # re-dispatched meanwhile: that turn owns the row now
        async def _fail() -> None:
            message_id = _turn_message_id(event)
            await self._after_start_write(message_id)  # its own start write may still be in flight
            if message_id not in self._turn_claims():
                await asyncio.to_thread(self._record_discord_processing_complete, event, ProcessingOutcome.FAILURE)
        task = asyncio.ensure_future(_fail())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
