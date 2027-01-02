"""Photos sent while a turn runs, in ``busy_input_mode: steer`` or captioned ``/steer``.

A steer is text, so a photo rides it the way ``session.steer`` attachments do: as a note naming the
saved file, which the running agent opens with ``vision_analyze`` (``steer_media_text``). Whatever
cannot ride one completely stays with the caller's queue, its event untouched.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from agent.i18n import t
from gateway.platforms.event import MessageEvent
from persistence.core.errors import AuthorityRefusal

# Log-record parity with the busy path.
logger = logging.getLogger("gateway.run")

# What adapters put in ``event.text`` for a photo without a caption.
_NO_CAPTION = frozenset({"(attachment)", "(The user sent a message with no text content)"})


def photos_only(event: MessageEvent) -> bool:
    """Every attachment is an image and none failed to arrive; any other mix keeps the queue."""
    from gateway.run import _event_media_is_image
    count = len(event.media_urls or [])
    return bool(count) and not event.attachment_note and all(_event_media_is_image(event, i) for i in range(count))


def _can_look(agent: Any) -> bool:
    """The agent can open a saved image: a queued photo reaches one without ``vision_analyze`` as
    pixels or a description, a path would tell it nothing."""
    from agent.tool_executor import _tool_search_scoped_names
    from session_rules.tool_call_entries import TOOL_CALL_NAME
    names = getattr(agent, "valid_tool_names", None) or ()
    return "vision_analyze" in names or (
        TOOL_CALL_NAME in names and "vision_analyze" in _tool_search_scoped_names(agent))


def _steer_text(agent: Any, paths: list[str], text: str) -> Optional[str]:
    """*text* with a note per photo, each a copy held for main's media age: no admission row will own
    a steered photo, and the adapter's own cached file may be gone before the agent looks."""
    from gateway.session_busy_controls import steer_media_text
    from gateway.session_ingress_media import capture_lease, capture_native_media, hold_unadmitted_media
    from terminal_backends.credential_files import to_agent_visible_cache_path
    if not _can_look(agent):
        return None
    with capture_lease():
        kept = [reference["path"] for reference in capture_native_media(paths)]
        hold_unadmitted_media(kept)
    for raw, path in zip(paths, kept):
        visible = to_agent_visible_cache_path(path, host_spill=True)
        if not visible:
            return None  # the agent's sandbox cannot open it
        text = text.replace(raw, visible)  # a replied-to photo's note names the adapter's file
    return steer_media_text(text, kept, ["image/*"] * len(kept))


def with_photo_context(event: MessageEvent, text: str) -> str:
    """A steered photo keeps what its own turn would have opened with: the thread history and the
    quoted message. Other steers are unchanged."""
    if not photos_only(event):
        return text
    if event.channel_context:
        text = f"{event.channel_context}\n\n[New message]\n{text}"
    if event.reply_to_text and event.reply_to_message_id:
        from gateway.inbound_reply_context import reply_pointer
        replied_to = (event.source.platform, event.source.chat_id, event.reply_to_message_id)
        quote = reply_pointer(str(event.reply_to_text), own_message=bool(event.reply_to_is_own_message),
                              replied_to=replied_to)
        text = f"{quote}\n\n{text}"
    return text


async def steer_photos(runner: Any, event: MessageEvent, session_key: str, caption: Optional[str] = None) -> bool:
    """Steer *event*'s photos and caption into the running turn. False when that turn did not take
    them (none running, it ended meanwhile, it refused, it cannot look at images): queue *event*."""
    from agent.interrupt_control import turn_steering_over
    from gateway.run import _AGENT_PENDING_SENTINEL

    def running() -> Any:
        state = runner._peek_session_state(session_key)
        return state.turn.agent if state else None

    agent = running()
    if not photos_only(event) or agent is None or agent is _AGENT_PENDING_SENTINEL or not hasattr(agent, "steer"):
        return False
    text = ((event.text if caption is None else caption) or "").strip()
    try:
        async with runner._async_profile_scope_for_source(event.source):
            note = await asyncio.to_thread(
                _steer_text, agent, list(event.media_urls), "" if text in _NO_CAPTION else text)
    except (AuthorityRefusal, OSError) as exc:
        logger.warning("Photo for session %s could not be kept for the running turn, queueing it: %s", session_key, exc)
        return False
    # The turn can end while the files are copied: a steer into a finished agent reaches nobody.
    if note is None or running() is not agent or turn_steering_over(agent) or not runner._try_agent_verb(
            agent, "steer", note, session_key, event=event):
        return False
    runner._fold_into_running_turn(agent, session_key, event)
    return True


async def steer_priority_photos(runner: Any, event: MessageEvent, source: Any, session_key: str) -> bool:
    """The in-process fast path's check ahead of its photo queue: steer mode only, never into a drain."""
    return (runner._effective_busy_input_mode(source) == "steer" and not runner._draining
            and await steer_photos(runner, event, session_key))


async def steer_command_photos(runner: Any, event: MessageEvent, session_key: str, source: Any) -> Optional[str]:
    """``/steer [text]`` captioning photos: its reply once the running turn took them, else None."""
    caption = event.get_command_args().strip()
    if not await steer_photos(runner, event, session_key, caption):
        return None
    await runner._release_clarify_owning_turn(session_key, source)
    agent = runner._session_state(session_key).turn.agent
    target = t("gateway.steer.target_subagents" if runner._agent_has_active_subagents(agent)
               else "gateway.steer.target_run")
    preview = " ".join(filter(None, ("🖼️" * len(event.media_urls), caption)))
    return t("gateway.steer.queued", target=target, preview=preview[:60] + ("..." if len(preview) > 60 else ""))
