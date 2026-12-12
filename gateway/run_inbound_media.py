"""Inbound attachment re-homing for multiplexed gateways and the durable form of an image turn
(moved out of ``gateway/run_inbound.py``)."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

from gateway.platforms.event import MessageEvent

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


def rehome_inbound_media(event: MessageEvent) -> None:
    """Move adapter-cached attachments into the ACTIVE profile's ``cache/`` and repoint the event.

    Adapters download and cache an attachment BEFORE the gateway routes the event to a profile, so
    on a multiplexed gateway the file lands under the launch home while the routed turn's sandbox
    mounts (``get_cache_directory_mounts``) and vision's ``_media_cache_roots`` resolve the routed
    profile's ``cache/`` — the agent is handed a mounted, empty directory (#101134). Runs inside the
    routed scope at the shared preprocessing choke point (every adapter, every media kind); a no-op
    when the active home is the launch home, and idempotent (a moved entry is no longer under it).
    """
    if not event.media_urls:
        return
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
    active, launch = Path(get_hermes_home()), Path(get_routing_process_hermes_home())
    if hermes_home_key(active) == hermes_home_key(launch):
        return
    from terminal_backends.credential_files import to_agent_visible_cache_path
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
        agent_path = to_agent_visible_cache_path(str(dest))
        if event.text and raw in event.text:  # note an adapter already baked in (observed/replied media)
            event.text = event.text.replace(raw, agent_path)
        # A queued voice note's transcript (``_gateway_pending_stt_text``) was built before this move
        # and carries the audio marker's old path; it replaces ``event.text`` for the turn.
        pending = getattr(event, "_gateway_pending_stt_text", None)
        old_agent_path = to_agent_visible_cache_path(raw)
        if pending and old_agent_path in pending:
            event._gateway_pending_stt_text = pending.replace(old_agent_path, agent_path)
    event.media_urls = rewritten


def record_vision_note(event: Any, message_text: str, enriched: str, image_paths: list[str]) -> str:
    """``enriched``, remembering on *event* the exact text-mode vision note it put ahead of
    *message_text* (a description plus the host cache path, written for the model) so
    ``durable_user_text`` can swap it for image refs. Native routing adds no note."""
    noted = isinstance(enriched, str) and enriched != message_text and enriched.endswith(message_text)
    event._gateway_vision_note = (
        (enriched[:len(enriched) - len(message_text)], list(image_paths)) if noted else None)
    if event._gateway_vision_note is not None:
        # TurnRunner replaces the prepared message with api_text when supplied.
        # Keep the vision description on that model-only path as well.
        from gateway.session_cli_turn import cli_turn, rebind_api_text
        message_id = getattr(event, "message_id", None)
        if api_text := cli_turn(message_id).get("api_text"):
            rebind_api_text(message_id, event._gateway_vision_note[0] + api_text)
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
