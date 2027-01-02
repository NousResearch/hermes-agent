"""Inbound attachment re-homing for multiplexed gateways and the durable form of an image turn
(moved out of ``gateway/run_inbound.py``)."""

from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import replace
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
        if raw in event.media_origin:
            event.media_origin[str(dest)] = event.media_origin.pop(raw)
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


def unprepared_user_text(event: Any) -> str:
    """The durable user text of an event whose turn ended before its text was prepared: what the sender
    typed (references as chips, as a finished turn stores them) plus a ref per attachment the text does
    not name, so a message that is only a photo is not stored as nothing."""
    from agent.context_references import format_reference_value, parse_context_references, render_reference_chips
    from gateway.run import _event_media_is_image
    text = durable_user_text(event, event.text) if isinstance(event.text, str) else ""
    text = render_reference_chips(text, parse_context_references(text))
    refs = [f"@{'image' if _event_media_is_image(event, i) else 'file'}:{format_reference_value(path)}"
            for i, path in enumerate(event.media_urls or []) if path and path not in text]
    return "\n".join(part for part in (text, *refs) if part)


_HERMES_CACHE_MARKERS = frozenset({"native-inputs", *(f"{k}_cache" for k in _OBSERVED_DIRS)})
_HERMES_CACHE_SUBDIRS = frozenset(_OBSERVED_DIRS.values())
_ABS_OR_HOME_RE = re.compile(r"^(?:/|\\\\|~[/\\]|[A-Za-z]:[/\\])")
_ATTACHMENT_REF_RE = re.compile(r"^(?:\[[^\[\]\n]+\] )?@(?:image|file):(.+)$")
_GATEWAY_NOTE_RE = re.compile(
    r"^(?:\[[^\[\]\n]+\] )?\[(?:"
    r"(?P<voice>voice message could not be transcribed|The user sent a voice message: )"
    r"|User sent (?:an image|audio|a video|a file): "
    r"|The user sent (?:an audio file|a video) attachment: "
    r"|The user sent a (?:text )?document: "
    r"|The user attached (?:an image with this message\. |(?:an audio file|a video) at: )"
    r"|User attached file: "
    r"|(?:Replied-to )?(?:image|video|audio|document) (?>'[^\n]*?' (?:saved at: |unavailable in this sandbox))"
    r"|(?:Image|Audio|Video) attached at: "
    r"|Video frames from (?>[^\n]+? \| )"
    r"|The user sent an image(?> but [^\n]*?vision_analyze|\. File unavailable)"
    r"|If you need a closer look, use vision_analyze "
    r")[^\n]*\][^\n]*$"
)


def _is_hermes_cache_ref(line: str) -> bool:
    """True when *line* is a standalone ``@image:``/``@file:`` ref into Hermes' attachment cache."""
    match = _ATTACHMENT_REF_RE.match(line)
    if not match:
        return False
    raw = match.group(1)
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in '`"\'' and raw[0] not in raw[1:-1]:
        path = raw[1:-1]
    elif any(ch.isspace() for ch in raw) and not all(q in raw for q in '`"\''):
        return False
    else:
        path = raw
    if not _ABS_OR_HOME_RE.match(path):
        return False
    parents = [p.lower() for p in path.replace("\\", "/").split("/") if p][:-1]
    return bool(
        _HERMES_CACHE_MARKERS.intersection(parents)
        or any(parents[i] == "cache" and parents[i + 1] in _HERMES_CACHE_SUBDIRS for i in range(len(parents) - 1))
    )


def undo_preview_text(text: str) -> str:
    """Strip gateway attachment notes and Hermes cache refs for the ``/undo`` preview."""
    if not text:
        return text
    removed: set[str] = set()
    kept: list[str] = []
    for line in text.split("\n"):
        candidate = line.rstrip("\r")
        if match := _GATEWAY_NOTE_RE.match(candidate):
            removed.add("voice" if match.group("voice") else "attachment")
        elif _is_hermes_cache_ref(candidate):
            removed.add("attachment")
        else:
            kept.append(line)
    if not removed:
        return text
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return body or ("[voice message]" if removed == {"voice"} else "[attachment]")


async def clarify_reply(runner: Any, event: MessageEvent, source: Any, pending: Any) -> tuple[str, str, bool]:
    """``(typed, answer, has_file)`` for a reply to the question *pending*. *typed*, the sender's own words,
    decides whether it is a pick or a command and is what the answered card shows. *answer* is for the
    waiting tool: on a free-text answer, everything the message says plus a path note per file the sender
    sent. A file on the message they replied to is context, never their answer."""
    if not event.media_urls:
        text = await runner._prepare_clarify_reply_text(event)
        return text, text, False
    from approval.clarify_gateway import is_selection
    from gateway.run import _event_media_is_stt_input
    async with runner._async_profile_scope_for_source(source):  # the asking agent's sandbox, cache and STT
        rehome_inbound_media(event)
        own = [i for i, path in enumerate(event.media_urls) if event.media_origin.get(path) != "quoted"]
        speech = [i for i in own if _event_media_is_stt_input(event, i)]
        # A typed reply to a voice note is only its typed text (``_prepare_clarify_reply_text``).
        text = getattr(event, "_telegram_replied_voice_typed_text", None) or event.text or ""
        typed = (text if event.typed_text is None else event.typed_text).strip()
        if not own:
            typed = typed or text.strip()
        elif typed == runner._EMPTY_TEXT_PLACEHOLDER:
            typed = ""
        if speech:
            said, transcripts = await runner._transcribe_pending_audio_event_once(event)
            heard = "\n\n".join(t.strip() for t in transcripts if t.strip())
            if speech == own:  # voice alone answers with what was said; unheard, the question stays open
                return heard, heard, False
            text, typed = said or "", typed or heard
        takes_text = not pending.choices or pending.awaiting_text
        if not takes_text or is_selection(pending, typed, with_file=bool(own)):
            return typed, typed, bool(own)
        notes = "\n\n".join(_attachment_note(runner, event, i) for i in own if i not in speech)
        return typed, (runner._prepend_media_prefix(notes, text) if notes else text).strip(), bool(own)


def _attachment_note(runner: Any, event: MessageEvent, i: int) -> str:
    """The path note a normal turn gives attachment *i*. An image gets a path too, not a description:
    the agent is waiting."""
    one = replace(event, **{name: getattr(event, name)[i:i + 1] for name in (
        "media_urls", "media_types", "media_text_inlined", "media_filenames")})
    path, names = one.media_urls[0], runner._inbound_original_names(one)
    images, _stt, audio_files, videos = runner._classify_inbound_media(one, True)
    note = runner._prepend_inbound_media_file_notes("", audio_files, videos, names)
    note = runner._prepend_inbound_document_notes(one, note)
    if images:
        _display, visible = runner._inbound_attachment_display_name(path, names.get(path, ""))
        where = (f"It is saved at: {visible}. Look at it with vision_analyze (image_url: {visible}) when the "
                 "answer depends on it.") if visible else "File unavailable in this sandbox."
        note = f"[The user sent an image. {where}]"
    if event.media_origin.get(path) == "forwarded":
        note = note.replace("[The user sent ", "[The user forwarded ", 1)
    return note.strip()


def _build_document_context_note(
    display_name: str, agent_path: str | None, mtype: str, *, content_inlined: bool = True) -> str:
    """Context note prepended to a user turn when they attach a document.
    ``content_inlined=False`` = cached without content, so tell the agent to read it. Binary docs must
    say *extract* the text; "ask the user" made it punt."""
    if agent_path is None:
        inline = " Its content has been included below." if content_inlined else ""
        return f"[The user sent a document: '{display_name}'. File unavailable in this sandbox.{inline}]"
    if mtype.startswith("text/") and content_inlined:
        return (
            f"[The user sent a text document: '{display_name}'. Its content has been included below. "
            f"The file is also saved at: {agent_path}]")
    if mtype.startswith("text/"):
        return (
            f"[The user sent a text document: '{display_name}'. It is saved at: {agent_path}. "
            f"Its content is not inlined here. Read the cached file yourself before answering "
            f"when the user's request involves its contents.]")
    return (
        f"[The user sent a document: '{display_name}'. It is saved at: {agent_path}. "
        f"Its text is not inlined here (it's a binary format such as PDF or DOCX). "
        f"To read it, extract the document's text yourself — for example with the "
        f"terminal tool or the pdf skill's OCR support — before answering, instead "
        f"of asking the user to paste the contents.]")
