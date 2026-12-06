"""Inbound attachment re-homing for multiplexed gateways, the ``transform_inbound_media`` plugin hook,
and the durable form of an image turn (moved out of ``gateway/run_inbound.py``)."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import stat
from pathlib import Path
from typing import Any, Optional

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


TRANSFORM_INBOUND_MEDIA_HOOK = "transform_inbound_media"
# Lower bound of the ceiling on the whole hook call. Transcoding a video takes minutes, far past the
# per-callback ``plugins.hook_callback_timeout`` default, so that setting only ever raises it.
_TRANSFORM_CEILING_FLOOR_SECS = 300.0
# ``(new_subpath, legacy_name)`` of the gateway media caches (``gateway/platforms/base.py`` getters):
# the only places a replacement attachment may live. Not all of ``cache/``: it also holds tool spillover
# and pruned tool results, which must never reach vision, STT or the agent as "the user's file".
_DOCUMENT_CACHE_DIR = ("cache/documents", "document_cache")
_MEDIA_CACHE_DIRS = (("cache/images", "image_cache"), ("cache/audio", "audio_cache"),
                     ("cache/videos", "video_cache"), _DOCUMENT_CACHE_DIR,
                     ("cache/screenshots", "browser_screenshots"))
_NO_TRANSFORM: tuple[Optional[str], frozenset[str]] = (None, frozenset())


def _transform_ceiling() -> Optional[float]:
    from hermes_cli.plugins import _resolve_hook_callback_timeout
    timeout = _resolve_hook_callback_timeout()
    return max(_TRANSFORM_CEILING_FLOOR_SECS, timeout) if timeout > 0 else None


def _media_cache_roots() -> tuple[list[Path], Path]:
    """``(roots, retained)``: the media cache dirs in use, selected as the getters select them
    (``get_hermes_dir``: a populated legacy dir wins), and the native-inputs store of admitted
    originals inside the document one (``native_inputs_store``). Resolved, never created: the
    layout not in use is not a root, so a retained store left under it is outside every root.
    Each layout is read once: the store comes from the document root already selected, so a
    legacy dir populated mid-call cannot give the allowlist and the deny different layouts."""
    from hermes_constants import get_hermes_dir
    selected = {pair: get_hermes_dir(*pair) for pair in _MEDIA_CACHE_DIRS}
    return ([root.resolve() for root in selected.values()],
            (selected[_DOCUMENT_CACHE_DIR] / "native-inputs").resolve())


def _accept_new_media_file(raw: str, roots: list[Path], retained: Path) -> Optional[str]:
    """Resolved path of a file a plugin made, when the gateway may hand it on: a regular file with one
    link, no larger than the inbound media cap, inside a media cache in use and outside the native-inputs
    store (admitted originals); else ``None``. Not following a symlink also refuses one pointing inside."""
    from agent.file_safety import deny_path_under
    from gateway.platforms.base import get_inbound_media_max_bytes
    path = Path(raw)
    if not path.is_absolute() or stat.S_ISLNK(path.lstat().st_mode):
        return None
    real = path.resolve(strict=True)
    if not any(real.is_relative_to(root) for root in roots) or deny_path_under(real, retained):
        return None
    info = os.stat(real, follow_symlinks=False)
    limit = get_inbound_media_max_bytes()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or (limit > 0 and info.st_size > limit):
        return None
    return str(real)


def _validated_attachments(result: Any, inputs: list[dict[str, Any]]) -> Optional[tuple]:
    """``(attachments, note)`` from one callback's return, or ``None`` when any part is invalid (the
    whole return is refused). An attachment naming an input's path passes through with that input's
    path, name and inlined flag; any other path must pass :func:`_accept_new_media_file`, all against
    one selection of the cache roots."""
    if not isinstance(result, dict) or not isinstance(result.get("attachments"), list):
        return None
    note = result.get("note")
    if note is not None and not isinstance(note, str):
        return None
    by_real = {os.path.realpath(item["path"]): item for item in inputs}
    accepted, layout = [], None
    for item in result["attachments"]:
        if not isinstance(item, dict):
            return None
        path, mime, name = item.get("path"), item.get("mime_type"), item.get("original_name", "")
        if not (isinstance(path, str) and path and isinstance(mime, str) and mime.strip()
                and isinstance(name, str)):
            return None
        source = by_real.get(os.path.realpath(path))
        if source is not None:
            accepted.append({**source, "mime_type": mime.strip(), "new": False})
            continue
        try:
            layout = layout or _media_cache_roots()
            real = _accept_new_media_file(path, *layout)
        except (OSError, ValueError, RuntimeError):
            real = None
        if real is None:
            logger.debug("%s: refused %r (not a regular file in a gateway media cache)",
                         TRANSFORM_INBOUND_MEDIA_HOOK, path)
            return None
        accepted.append({"path": real, "mime_type": mime.strip(), "original_name": name,
                         "text_inlined": None, "new": True})
    return accepted, (note.strip() or None) if note else None


async def transform_inbound_media(event: MessageEvent, source: Any, session_key: str) -> tuple:
    """Fire ``transform_inbound_media`` and apply the first valid replacement to *event*'s media.

    Returns ``(note, new_paths)``: the plugin's note for the agent (spliced in as literal text, never
    expanded as ``@`` references) and the files the plugin made, so derived audio reaches STT whatever
    the message type. Fail-open: no callback, a refused, raising or slow return leaves the media as
    they were. The payload is a plain snapshot; the four parallel media lists are replaced together."""
    if not event.media_urls:
        return _NO_TRANSFORM
    from hermes_cli.lifecycle import ainvoke_hook, has_hook
    if not has_hook(TRANSFORM_INBOUND_MEDIA_HOOK):
        return _NO_TRANSFORM
    types, names = event.media_types or [], getattr(event, "media_filenames", None) or []
    inlined = getattr(event, "media_text_inlined", None) or []
    inputs = [{"path": p, "mime_type": types[i] if i < len(types) else "",
               "original_name": names[i] if i < len(names) else "",
               "text_inlined": inlined[i] if i < len(inlined) else None} for i, p in enumerate(event.media_urls)]
    try:
        results = await asyncio.wait_for(ainvoke_hook(
            TRANSFORM_INBOUND_MEDIA_HOOK,
            attachments=[{k: item[k] for k in ("path", "mime_type", "original_name")} for item in inputs],
            message_type=getattr(event.message_type, "value", ""),
            platform=source.platform.value if source.platform else "", session_key=session_key,
            # The turn's session message id (``HERMES_SESSION_MESSAGE_ID``, ``GatewayRunner._set_session_env``);
            # ``event.message_id`` can differ (a debounced merge advances it, voice joins clear the source's).
            message_id=str(source.message_id) if source.message_id else ""), _transform_ceiling())
        valid = [v for v in (_validated_attachments(r, inputs) for r in results) if v is not None]
    except asyncio.CancelledError:
        raise
    except Exception:  # TimeoutError included: the original media go ahead
        logger.warning("%s failed; keeping the original media", TRANSFORM_INBOUND_MEDIA_HOOK, exc_info=True)
        return _NO_TRANSFORM
    if len(valid) < len(results):
        logger.warning("%s: ignored %d invalid result(s): wrong shape, or a path that is not a regular "
                       "file in a gateway media cache", TRANSFORM_INBOUND_MEDIA_HOOK, len(results) - len(valid))
    if not valid:
        return _NO_TRANSFORM
    if len(valid) > 1:
        logger.warning("%s: skipped %d valid result(s) after the first in registration order won",
                       TRANSFORM_INBOUND_MEDIA_HOOK, len(valid) - 1)
    attachments, note = valid[0]
    event.media_urls = [a["path"] for a in attachments]
    event.media_types = [a["mime_type"] for a in attachments]
    event.media_filenames = [a["original_name"] for a in attachments]
    event.media_text_inlined = [a["text_inlined"] for a in attachments]
    return note, frozenset(a["path"] for a in attachments if a["new"])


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
