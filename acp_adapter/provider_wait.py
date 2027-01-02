"""Tell the editor why a turn is silent: the agent's own line for a provider wait (a rate limit's
``retrying in 75s``, an outage, no network). The gateway marks it on ``thinking.delta`` with ``wait``, the longest
it can last. It stops then, or at the first event that ends the wait for the gateway too.

A client that advertises ACP's session notices gets a ``notice``, which it shows outside the chat. Any other
client gets a thought chunk with a ``messageId`` of its own: every client knows that update and none adds it to
the answer. Neither is stored or replayed.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any
import uuid

import acp

from gateway.session_events import ends_provider_wait

logger = logging.getLogger(__name__)

#: A shorter wait ends before anyone wonders, so it is not announced.
ANNOUNCE_AFTER = 5
#: One more line this often while the wait lasts: a client may end a turn that sends nothing for minutes.
REFRESH_EVERY = 60


def client_supports_notices(initialize_params: Any) -> bool:
    """``clientCapabilities.session.notices``, read raw: the pinned SDK's model drops the field."""
    value = initialize_params
    for key in ("clientCapabilities", "session", "notices"):
        value = value.get(key) if isinstance(value, dict) else None
    return isinstance(value, dict)


class ProviderWaits:
    def __init__(self, agent):
        self._agent = agent  # its ``_conn`` arrives after construction
        self._waits: dict[str, tuple[str, asyncio.Task]] = {}  # session -> (line, the task that tells it)
        self.notices = False

    def observe(self, kind, sid, editor_id, payload):
        """One gateway event: it ends the session's wait, starts one, or concerns neither."""
        if kind != "thinking.delta" and not ends_provider_wait(kind, payload):
            return
        self.end(sid)
        if kind == "thinking.delta" and payload.get("wait") and self._agent._conn:
            line = payload["text"]
            self._waits[sid] = line, asyncio.create_task(self._tell(editor_id, line, payload["wait"]))

    def resync(self, sid, notice):
        """After a replay gap, which may have hidden the end: keep the wait only if the gateway still shows it."""
        if sid in self._waits and self._waits[sid][0] != notice:
            self.end(sid)

    def end(self, sid=None):
        """End one session's wait, or every wait."""
        for key in [sid] if sid is not None else list(self._waits):
            if (wait := self._waits.pop(key, None)) is not None:
                wait[1].cancel()

    async def _tell(self, editor_id, line, seconds):
        message_id, pause, minutes = str(uuid.uuid4()), ANNOUNCE_AFTER, 0
        try:
            while seconds > pause:
                await asyncio.sleep(pause)
                await self._send(editor_id, line, message_id)
                seconds, pause, minutes = seconds - pause, REFRESH_EVERY, minutes + 1
                line = f"⏳ still waiting ({minutes} min so far)"
        except Exception:
            # Boundary: display only; a detached editor must not fail the turn.
            logger.debug("ACP provider wait not shown", exc_info=True)

    async def _send(self, editor_id, line, message_id):
        conn = self._agent._conn
        if self.notices:  # raw: the pinned SDK has no ``notice`` update
            await conn._conn.send_notification("session/update", {"sessionId": editor_id, "update": {
                "sessionUpdate": "notice", "severity": "info", "title": line}})
            return
        update = acp.update_agent_thought_text(line + "\n")
        update.message_id = message_id
        await conn.session_update(session_id=editor_id, update=update)
