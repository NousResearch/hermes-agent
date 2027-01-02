"""Wake held replies when the peer writes again (moved out of ``gateway/run_inbound.py``).

A platform that only accepts replies (iLink, ...) refuses outbound text until the contact messages
the bot; the delivery ledger holds that text. Adapting the send result is the adapter's job, but the
gateway also releases held rows on the next accepted inbound message so an adapter build that only
reports the platform's refusal wording still delivers instead of keeping the text until the 24h TTL.
"""

from __future__ import annotations

import asyncio
import logging

from gateway.session import SessionSource

logger = logging.getLogger("gateway.run")


class GatewayInboundPeerMixin:
    def _hm_release_peer_writes(self, source: SessionSource, text: str) -> None:
        """Reopen the platform's send window: flush what the ledger held for this chat.

        Adapters that support this call ``redeliver_after_peer_wrote`` themselves; the ledger's
        per-chat lock and atomic claim make the second call a no-op. Runs in the background so a
        backlog of held texts never delays the turn this message starts.
        """
        adapter = self._delivery_adapter_for(source)
        release = getattr(adapter, "redeliver_after_peer_wrote", None)
        if not callable(release):
            return

        async def flush() -> None:
            try:
                await release(source.chat_id, text)
            except Exception:
                logger.exception("Held reply flush failed for %s:%s", source.platform.value, source.chat_id)

        self._retain_background_task(asyncio.create_task(flush()))
