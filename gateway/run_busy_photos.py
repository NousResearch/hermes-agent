"""Photos sent while a turn runs, in ``busy_input_mode: steer``.

A steer is text, so a photo rides it the way ``session.steer`` attachments do: as a note naming the
saved file, which the running agent opens with ``vision_analyze`` (``steer_media_text``).
"""

from __future__ import annotations

from typing import Any

from gateway.platforms.event import MessageEvent


def photos_only(event: MessageEvent) -> bool:
    """Every attachment is an image and none failed to arrive; any other mix keeps the queue."""
    from gateway.run import _event_media_is_image
    count = len(event.media_urls or [])
    return bool(count) and not event.attachment_note and all(_event_media_is_image(event, i) for i in range(count))


async def steer_photos(runner: Any, event: MessageEvent, session_key: str) -> bool:
    """Steer *event*'s photos and caption into the running turn; False leaves *event* to the queue."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    from gateway.session_busy_controls import steer_media_text
    state = runner._peek_session_state(session_key)
    agent = state.turn.agent if state else None
    if not photos_only(event) or agent is None or agent is _AGENT_PENDING_SENTINEL or not hasattr(agent, "steer"):
        return False
    text = steer_media_text(event.text or "", event.media_urls, ["image/*"] * len(event.media_urls))
    if not runner._try_agent_verb(agent, "steer", text, session_key, event=event):
        return False
    runner._fold_into_running_turn(agent, session_key, event)
    return True
