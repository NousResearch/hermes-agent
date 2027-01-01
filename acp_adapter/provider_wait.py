"""Tell the editor why a turn is silent: the agent's own line for a provider wait (a rate limit's
``retrying in 75s``, a reconnect, no network), which the gateway marks ``wait`` on ``thinking.delta``.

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

logger = logging.getLogger(__name__)

#: A shorter wait ends before anyone wonders, so it is not announced.
ANNOUNCE_AFTER = 5
#: One more line this often while the wait lasts: a client may end a turn that sends nothing for minutes.
REFRESH_EVERY = 60

#: Event families that mean the turn moved on, or that its status line was rewritten.
_WAIT_ENDING = frozenset({"message", "reasoning", "thinking", "tool", "turn"})


def client_supports_notices(initialize_params: Any) -> bool:
    """``clientCapabilities.session.notices``, read raw: the pinned SDK's model drops the field."""
    value = initialize_params
    for key in ("clientCapabilities", "session", "notices"):
        value = value.get(key) if isinstance(value, dict) else None
    return isinstance(value, dict)


class ProviderWaits:
    def __init__(self, agent):
        self._agent = agent  # its ``_conn`` arrives after construction
        self._tasks: dict[str, asyncio.Task] = {}
        self.notices = False

    def observe(self, kind, sid, editor_id, payload):
        """One gateway event: it ends the session's wait, starts one, or concerns neither."""
        if str(kind).partition(".")[0] not in _WAIT_ENDING:
            return
        self.end(sid)
        if kind == "thinking.delta" and payload.get("wait") is True and self._agent._conn:
            self._tasks[sid] = asyncio.create_task(self._tell(editor_id, payload["text"]))

    def end(self, sid=None):
        """End one session's wait, or every wait."""
        for key in [sid] if sid is not None else list(self._tasks):
            if (task := self._tasks.pop(key, None)) is not None:
                task.cancel()

    async def _tell(self, editor_id, line):
        message_id, minutes = str(uuid.uuid4()), 0
        try:
            await asyncio.sleep(ANNOUNCE_AFTER)
            while True:
                await self._send(editor_id, line, message_id)
                await asyncio.sleep(REFRESH_EVERY)
                minutes += 1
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
