"""Slack's native Stop button (``agent_session_stopped``) mapped onto the gateway's ``/stop``.

Slack shows a Stop control while an agent session is ``processing`` (any app that streams or
sets a thread status takes part in sessions). Clicking it sends ``agent_session_stopped`` and
nothing else: the work keeps running and the session reads "Stopping…" until the app moves it
off ``processing`` (https://docs.slack.dev/reference/events/agent_session_stopped/).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from gateway.platforms.helpers import authorization_ready

logger = logging.getLogger(__name__)


class SlackNativeStopMixin:
    async def interrupt_session_activity(self: Any, session_key: str, chat_id: str, metadata=None) -> None:
        """A stopped turn sends no final text, so its open native stream is closed here; a stream that
        replaced it while the interrupt was awaited belongs to a newer turn and stays open."""
        key = self._stream_key(chat_id, metadata)
        stream = self._active_streams.get(key)
        await super().interrupt_session_activity(session_key, chat_id, metadata)  # ty: ignore[unresolved-attribute]
        if stream is not None and self._active_streams.get(key) is stream:
            del self._active_streams[key]
            await self._seal_stream(key, stream)

    async def _handle_agent_session_stopped(self: Any, event: dict, body: Optional[dict] = None) -> None:
        channel_id = str(event.get("channel") or "")
        thread_ts = str(event.get("thread_ts") or "")
        user_id = str(event.get("user") or "")
        if not (channel_id and thread_ts and user_id):
            logger.debug("[Slack] agent_session_stopped without channel/thread/user: %s", event)
            return
        # Resolved like the message that started the turn, so both name the same session.
        team_id = (self._event_team_id(event, body, install_set=getattr(self, "_team_clients", None))
                   or self._team_in_install_set(self._channel_team.get(channel_id, "")))
        # A click from a gated channel or an unauthorized user changes nothing, status included.
        if self._slash_channel_gated(channel_id) or await authorization_ready(self) and (
                self._early_reject_unauthorized(
                    user_id, channel_id, channel_id.startswith("D"), thread_id=thread_ts)):
            return
        # A typed /stop in the same thread, except that it never reaches a turn of another thread
        # (``gateway/stop_processes.py::runs_a_stop_may_end`` reads ``stop_only_thread``).
        stop = await self._handle_slash_command({
            "command": "/stop", "text": "", "user_id": user_id, "channel_id": channel_id,
            "team_id": team_id, "thread_ts": thread_ts, "stop_only_thread": thread_ts})
        if stop is None:
            return
        if stop._gateway_accepted and (task := self._session_tasks.get(self._event_session_key(stop))):
            await asyncio.wait({task})  # no turn under this key: the command runs as its own task
        # Refused (admin-only /stop): the turn is still running. A tracked status or stream now is a newer turn's.
        thread_key = self._workspace_thread_key(team_id, channel_id, thread_ts)
        if not stop._interrupt_accepted or thread_key in self._active_streams or thread_key in self._active_status_threads:
            return
        # The legacy "" clear is not an Agent Sessions status; "active" is the documented exit.
        client = self._get_client(channel_id, team_id=team_id or None)
        if getattr(type(client), "agents_sessions_setStatus", None) is None:  # slack-sdk < 3.44
            return
        try:
            await client.agents_sessions_setStatus(channel_id=channel_id, thread_ts=thread_ts, status="active")
        except Exception:  # health: allow BLE001 -- best effort: the /stop itself already landed
            logger.debug("[Slack] agents.sessions.setStatus active after native stop failed", exc_info=True)
