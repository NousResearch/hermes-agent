"""Inbound attachment re-homing for multiplexed gateways and the durable form of an image turn
(moved out of ``gateway/run_inbound.py``)."""

from __future__ import annotations

import logging
import os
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


def _render_attachment(event: MessageEvent, raw: str, dest: str) -> None:
    # Queued voice turns consume the prepared transcript instead of event.text.
    pending = getattr(event, "_gateway_pending_stt_text", None)
    if not pending and (not event.text or raw not in event.text):
        return
    visible = to_agent_visible_cache_path(dest)
    def render(text: str) -> str:
        if not visible:
            text = text.replace(f"saved at: {raw}]", "unavailable in this sandbox]")
        return text.replace(raw, visible or "unavailable in this sandbox") if dest != raw or not visible else text

    if event.text:
        event.text = render(event.text)
    if pending:
        old = to_agent_visible_cache_path(raw)
        pending = render(pending)
        if old and old != raw and dest != raw:
            pending = pending.replace(old, visible or "unavailable in this sandbox")
        event.__dict__["_gateway_pending_stt_text"] = pending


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
    if hermes_home_key(active) == hermes_home_key(launch):
        for raw in event.media_urls:
            _render_attachment(event, raw, raw)
        return
    rewritten = list(event.media_urls)
    for i, raw in enumerate(event.media_urls):
        src = Path(raw)
        try:
            rel = src.relative_to(launch / "cache")
        except ValueError:
            continue
        dest = active / "cache" / rel
        try:
            if not src.is_file():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
        except OSError:
            logger.warning("Could not move inbound attachment %s into the routed profile's cache", raw, exc_info=True)
            continue
        rewritten[i] = str(dest)
        _render_attachment(event, raw, str(dest))
    event.media_urls = rewritten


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
