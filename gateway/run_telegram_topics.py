"""Telegram topic service updates consumed before gateway turn admission."""

import logging
from typing import TYPE_CHECKING

from gateway.config import Platform
from gateway.platforms.event import MessageEvent

if TYPE_CHECKING:
    from gateway.run_runtime_init import GatewayRuntimeInitMixin as _TopicsRuntimeHost
    from gateway.session import AsyncSessionStore, SessionSource
else:
    _TopicsRuntimeHost = object

logger = logging.getLogger("gateway.run")


class GatewayTelegramTopicsMixin(_TopicsRuntimeHost):
    if TYPE_CHECKING:
        @property
        def async_session_store(self) -> AsyncSessionStore: ...

        async def _hm_admit_event(self, event: MessageEvent) -> tuple[MessageEvent, SessionSource, bool] | None: ...

    async def _hm_admit_topic_event(self, event: MessageEvent):
        """Consume topic metadata after authorization, before any agent-turn path."""
        admitted = await self._hm_admit_event(event)
        if admitted is not None and await self._handle_telegram_forum_topic_name(admitted[0]):
            return None
        return admitted

    async def _handle_telegram_forum_topic_name(self, event: MessageEvent) -> bool:
        """Persist an authorized Telegram topic create/rename as the canonical session title."""
        metadata = getattr(event, "metadata", None) or {}
        name = metadata.get("telegram_forum_topic_name")
        source = getattr(event, "source", None)
        if (
            not isinstance(name, str)
            or not name.strip()
            or source is None
            or source.platform != Platform.TELEGRAM
            or not source.thread_id
        ):
            return False

        try:
            session_entry = await self.async_session_store.get_or_create_session(
                source, touch_activity=False
            )
            store = self.persistence
            if store is None:
                logger.warning(
                    "Could not store Telegram forum topic name: session database unavailable"
                )
            else:
                await store.aio.sessions.set_title(session_entry.session_id, name)
        except ValueError as exc:
            logger.warning("Could not store Telegram forum topic name: %s", exc)
        except Exception:
            logger.warning("Could not store Telegram forum topic name", exc_info=True)
        return True
