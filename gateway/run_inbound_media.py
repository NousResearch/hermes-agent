"""Inbound attachment re-homing for multiplexed gateways and the durable form of an image turn
(moved out of ``gateway/run_inbound.py``)."""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

from gateway.platforms.event import MessageEvent
from hermes_constants import get_hermes_dir, get_hermes_home, get_routing_process_hermes_home, hermes_home_key
from terminal_backends.credential_files import to_agent_visible_cache_path

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


_OBSERVED_DIRS = {"document": "documents", "image": "images", "audio": "audio", "video": "videos"}


def observed_media_text(content: str, metadata: dict | None) -> str:
    """Render the observation in this turn, without changing the saved transcript or its caption."""
    media = (metadata or {}).get("observed_media")
    if isinstance(media, dict) and isinstance(media.get("length"), int):
        kind = media.get("kind")
        prefix = content[:-media["length"]] + f"[{kind} '{media.get('name')}'"
    else:
        # Older rows have only the generated final line. Never resolve a path from chat text.
        prefix, _, location = content.rpartition(" saved at: ")
        if "] (not attached inline; to look at it use " not in location:
            return content
        kind = prefix.rpartition("\n")[2].partition(" '")[0].removeprefix("[")
    if not isinstance(kind, str) or kind not in _OBSERVED_DIRS:
        return content
    root = get_hermes_dir(f"cache/{_OBSERVED_DIRS[kind]}", f"{kind}_cache")
    return content if to_agent_visible_cache_path(str(root)) else f"{prefix} unavailable in this sandbox]"


def audio_marker(transcript: str | None, visible: str | None) -> str:
    if transcript is not None:
        return f'"{transcript}"\n[User sent audio: {visible or "unavailable in this sandbox"}]'
    location = f'available at: {visible}' if visible else 'unavailable in this sandbox'
    return f'[voice message could not be transcribed automatically; the audio is {location}]'


def unavailable_attachment(text: str, raw: str) -> str:
    # Native admission retains the basename but replaces the adapter URL with a digest path.
    # Match only a generated reply suffix; never look up a path taken from the caption.
    path = Path(raw)
    if path.parent.parent.name == 'native-inputs':
        text = re.sub(r"(\[Replied-to \w+ '[^\n]*?') saved at: [^\n\]]*[/\\]" + re.escape(path.name) + r'\]',
                      r'\1 unavailable in this sandbox]', text)
    return text.replace(f'saved at: {raw}]', 'unavailable in this sandbox]').replace(raw, 'unavailable in this sandbox')


def _render_attachment(event: MessageEvent, raw: str, dest: str | None) -> None:
    # Queued voice turns consume the prepared transcript instead of event.text.
    pending = getattr(event, "_gateway_pending_stt_text", None)
    if dest and not pending and not event.text:
        return
    visible = to_agent_visible_cache_path(dest, host_spill=True) if dest else None

    def render(text: str) -> str:
        if not dest and raw not in text:
            return f"[File unavailable in this sandbox]\n{text}"
        if not visible:
            return unavailable_attachment(text, raw)
        return text.replace(raw, visible) if dest != raw else text

    event.text = render(event.text or '')
    if pending:
        # A cached note was rendered under the launch profile, whose SSH/Docker alias
        # cannot be recovered by translating its host path under the receiving profile.
        clips = getattr(event, '_gateway_pending_stt_clips', {})
        if raw in clips:
            transcript, note = clips[raw]
            updated = audio_marker(transcript, visible) if transcript is not None or 'the audio is ' in note else note
            pending = pending.replace(note, updated, 1)
            clips[dest or raw] = (transcript, updated)
            if dest and dest != raw:
                del clips[raw]
        pending = render(pending)
        event.__dict__["_gateway_pending_stt_text"] = pending


def _destination(src: Path, launch: Path, active: Path) -> Path | None:
    for kind, subdir in _OBSERVED_DIRS.items():
        modern, legacy = f'cache/{subdir}', f'{kind}_cache'
        for root in (launch / modern, launch / legacy):
            if src.is_relative_to(root):
                return get_hermes_dir(modern, legacy, home=active) / src.relative_to(root)
    if src.is_relative_to(launch / 'cache'):
        return active / src.relative_to(launch)
    return None


def rehome_inbound_media(event: MessageEvent) -> None:
    """Move adapter-cached attachments into the ACTIVE profile's ``cache/`` and repoint the event.

    Adapters download and cache an attachment BEFORE the gateway routes the event to a profile, so
    on a multiplexed gateway the file lands under the launch home while the routed turn's sandbox
    mounts (``get_cache_directory_mounts``) and vision's ``_media_cache_roots`` resolve the routed
    profile's ``cache/`` — the agent is handed a mounted, empty directory (#101134). Runs inside the
    routed scope at the shared preprocessing choke point (every adapter, every media kind).
    Even when no move is needed, the receiving terminal decides which notes may name the file.
    """
    if not event.media_urls:
        return
    active, launch = Path(get_hermes_home()), Path(get_routing_process_hermes_home())
    same = hermes_home_key(active) == hermes_home_key(launch)
    failed = []
    rewritten = list(event.media_urls)
    for i, raw in enumerate(event.media_urls):
        if not raw:
            continue
        src = Path(raw)
        dest = None if same else _destination(src, launch, active)
        if not dest:
            _render_attachment(event, raw, raw)
            continue
        try:
            if not src.is_file():
                raise FileNotFoundError(raw)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
        except OSError:
            logger.warning("Could not move inbound attachment %s into the routed profile's cache", raw, exc_info=True)
            # Host consumers still need the bytes; only the annotation depends on terminal access.
            if src.is_file():
                _render_attachment(event, raw, raw)
                continue
            _render_attachment(event, raw, None)
            failed.append(i)
            continue
        rewritten[i] = str(dest)
        _render_attachment(event, raw, str(dest))
    event.media_urls = rewritten
    # Keep the parallel arrays aligned when a source cannot be used.
    if failed:
        for field in ('media_urls', 'media_types', 'media_text_inlined', 'media_filenames'):
            setattr(event, field, [item for i, item in enumerate(getattr(event, field)) if i not in failed])


def record_vision_note(event: Any, message_text: str, enriched: str, image_paths: list[str]) -> str:
    """``enriched``, remembering on *event* the exact text-mode vision note it put ahead of
    *message_text* (a description plus the host cache path, written for the model) so
    ``durable_user_text`` can swap it for image refs. Native routing adds no note."""
    noted = isinstance(enriched, str) and enriched != message_text and enriched.endswith(message_text)
    event._gateway_vision_note = (
        (enriched[:len(enriched) - len(message_text)], list(image_paths)) if noted else None)
    return enriched


def durable_user_text(event: Any, message_text: Any) -> Any:
    """Authored text for the durable user row: the Discord note peeled off
    (``strip_discord_triggering_note``) and this event's vision note swapped for
    ``@image:<path>`` refs, the form Desktop and Mobile render as a thumbnail under the typed
    text. Both notes keep riding ``message_text`` and so the replay-only ``api_content`` sidecar."""
    from gateway.run_inbound import strip_discord_triggering_note
    text = strip_discord_triggering_note(event, message_text)
    vision = getattr(event, "_gateway_vision_note", None)
    if not vision or not isinstance(text, str) or vision[0] not in text:
        return text
    from agent.context_references import format_reference_value
    note, image_paths = vision
    authored = text.replace(note, "", 1).rstrip("\n")
    present = set(authored.splitlines())
    refs = "\n".join(dict.fromkeys(
        ref for ref in (f"@image:{format_reference_value(p)}" for p in image_paths if os.path.exists(p))
        if ref not in present))
    if not refs:
        return authored or text
    return f"{authored}\n{refs}" if authored else refs


async def clarify_answer_text(runner: Any, event: MessageEvent, source: Any, pending: Any) -> tuple[str, str]:
    """``(answer, shown)`` for a reply to the clarify *pending*. The waiting tool gets the typed text
    plus a path note per attachment; the answered card in the chat shows only what the user typed.
    Runs under the routed profile, whose sandbox and cache the asking agent reads."""
    from approval.clarify_gateway import is_selection
    async with runner._async_profile_scope_for_source(source):
        text = await runner._prepare_clarify_reply_text(event)
        takes_text = not pending.choices or pending.awaiting_text
        unheard = not text and runner._pending_event_audio_paths(event)
        if not event.media_urls or not takes_text or unheard or text.startswith("/") or is_selection(pending, text):
            return text, text
        rehome_inbound_media(event)  # may rewrite paths quoted in the text, so read it again
        answer = _with_attachment_notes(runner, event, await runner._prepare_clarify_reply_text(event))
        return answer, text or "📎"


def _with_attachment_notes(runner: Any, event: MessageEvent, text: str) -> str:
    """*text* with the path note a normal turn gives each attachment. STT voice is excluded: it is
    already transcribed into *text*. Images get a path, not pre-analysis: the agent is waiting."""
    image_paths, _stt, audio_files, videos = runner._classify_inbound_media(event, True)
    names = runner._inbound_original_names(event)
    text = runner._prepend_inbound_media_file_notes(text, audio_files, videos, names)
    text = runner._prepend_inbound_document_notes(event, text)
    for path in reversed(image_paths):
        _display, visible = runner._inbound_attachment_display_name(path, names.get(path, ""))
        where = (f"It is saved at: {visible}. Look at it with vision_analyze (image_url: {visible}) when the "
                 "answer depends on it.") if visible else "File unavailable in this sandbox."
        text = f"[The user sent an image. {where}]\n\n{text}"
    return text.strip()
