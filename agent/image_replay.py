"""Re-attach images on turns whose history was rebuilt from the session DB.

The DB stores rows as text (``session_rules.turns._durable_content``): an image part becomes a
``[screenshot]`` line at its position (``[screenshot detail=low]`` when the caller chose a detail).
A turn rebuilt from the DB (every API-server request, ``--resume``, a gateway restart) therefore
showed the model that placeholder instead of the photo the user asked about one message earlier.
The bytes are not gone: the session-authority attach paths (CLI, the shared-gateway TUI, messaging
gateway, API server) commit them under the profile's content-addressed ``native-inputs/<sha256>/<name>``
and name that path in the same row (``[Image attached at: <path>]``,
written by ``image_routing.build_native_content_parts`` / ``session_api_media.restore_api_images``).

A native embed in a tool result (``vision_analyze``, the browser screenshot twin) is history too:
``retain_tool_image`` commits the bytes the model saw as ``tool_<sha256[:32]><ext>`` in the same
store and the tool names that path in its text part, so the tool row replays like a user row. The
window below does not apply to it: a live turn re-sends every tool image until
``image_eviction_policy`` retires it, so a rebuilt turn does too, or the cached prefix ends at the
first one. ``sweep_settled_media`` ages the files out like chat media.

On the WIRE COPY only, when this turn sends images natively, the ``vision.replay_recent_images``
newest images (default 3, 0 = off) go back as ``image_url`` parts; older ones drop in whole
batches of that size (``replay_frontier``), so the cached prefix is rewritten at most once per
batch rather than on every new photo. The data URL comes from the same
``_file_to_data_url`` the live turn used, so the rebuilt row is byte-identical to the request that
first sent it and the prompt-cache prefix holds. Only retained bytes under this profile's
``native-inputs`` whose digest still matches are replayed; remote URLs (they can expire and 400
every later turn), missing files (the gateway's settled-media sweep collects them after
``MEDIA_CACHE_MAX_AGE_HOURS``) and anything outside the window keep their ``[screenshot]`` text.

Audio files and videos come back the same way (:func:`replay_newest_clips`), for the newest message that
holds one. Text never opens a clip: its path must be one this chat's own admission records list as
attached, the bytes must match their digest, and the rebuilt parts must read back as exactly the saved
text. Any other saved clip becomes a note that it is not visible, so the model does not answer as if it were.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import logging
import math
import os
import re
import stat
import tempfile
import time
from pathlib import Path
from typing import Any, Optional
from session_rules.turns import _DURABLE_PART_TEXT, _IMAGE_PART_TYPES, _durable_content

logger = logging.getLogger(__name__)

DEFAULT_REPLAY_RECENT_IMAGES = 3
_HINT_RE = re.compile(r"^\[Image attached(?P<local> at)?: (?P<ref>.+)\]$")
# ``session_rules.turns._image_marker``: the live part's ``detail`` rides on its marker.
_MARKER_RE = re.compile(r"^\[screenshot(?: detail=(?P<detail>low|high|auto))?\]$")
# A saved clip (``agent.media_input``): a video is its label, one marker per frame, then its soundtrack's
# marker; an audio file is one marker, named by the hint line in the turn's text.
_VIDEO_LABEL_RE = re.compile(r"\[Video frames from (?P<path>.+) \| (?P<frames>\d+) frames? in order, [^|]*\]")
_AUDIO_HINT_RE = re.compile(r"\[Audio attached at: (?P<path>.+) \| [^|\]]*\]")
_AUDIO_MARKER = _DURABLE_PART_TEXT["input_audio"]({})
_NOT_VISIBLE = ("sent earlier in this chat and not visible in this request; if asked about it, say you cannot see or "
                "hear it now, never guess")


# Only the generated media notes on the final send copy change. Authored paths, stored hints,
# pixels, history ownership and the API's retry digest all keep their original representation.
_ATTACHMENT_LOCATION = re.compile(
    r"(?m)^(?P<label>\[Image attached at: |(?P<timed>\[(?:Audio|Video) attached at: |\[Video frames from )|"
    r"\[The user attached (?:an audio file|a video) at: |\[User attached file: |"
    r"\[User sent (?:audio|an image|a video|a file): |\[Shared attachment\] file: |"
    r"\[If you need a closer look, use vision_analyze with image_url: |"
    r"\[Examine it with the vision_analyze tool using image_url: |"
    r"\[The user (?:sent|attached) an image but [^\n]*?vision_analyze using image_url: |"
    r"\[The user (?:sent|attached) [^\n]*? saved at: |"
    r"\[(?:Replied-to )?(?:image|audio|video|document) '[^\n]*?' saved at: |"
    r"\[(?:audio|video) omitted: [^\n]*?; file at |"
    r"\[voice message could not be transcribed automatically; the audio is available at: )"
    r"(?P<location>(?P<root>[^\r\n\x00]{1,1024}?[/\\]native-inputs)[/\\](?P<digest>[a-f0-9]{64})[/\\]"
    # Timed labels end in the last " | " separator, even if the name itself resembles metadata.
    r"(?P<name>(?(timed)[^/\\\r\n\x00]{1,255}|[^/\\\r\n\x00]{1,255}?)))"
    r"(?=(?(timed) \| |(?: ~\]|\](?:\n|$)|\. Its |\n|$)))"
    # A steering note repeats the identical location as a tool argument on this line.
    r"(?:(?P<repeat>\. Its content is not inlined here: look at it yourself with "
    r"vision_analyze using image_url: )(?P=location)(?= instead of asking ))?")


_FENCE_LINE = re.compile(r"(?m)^ {0,3}(`{3,}|~{3,})([^\n]*)$")


def shorten_attachment_text(text: str, *, native_images: int | None) -> str:
    if 'native-inputs' not in text:
        return text
    from gateway.session_ingress_media import native_inputs_root, short_media_path
    from terminal_backends.credential_files import to_agent_visible_cache_path

    def replace(match: re.Match) -> str:
        if match['label'] == '[Image attached at: ' and (native_images is None or start + match.start() < native_images):
            return match[0]
        try:
            root = native_inputs_root()
            visible = to_agent_visible_cache_path(str(root))
            if visible is not None and match['root'] in (str(root), visible) and match['name'] not in ('.', '..'):
                path = root / match['digest'] / match['name']
                alias = short_media_path(path)
                if alias is not None and (shown := to_agent_visible_cache_path(str(alias))):
                    # The native frame label is also the host video reader's file handle.
                    if match['label'] == '[Video frames from ' and shown != str(alias):
                        return match[0]
                    return match['label'] + shown + (match['repeat'] + shown if match['repeat'] else '')
        except (OSError, ValueError, RuntimeError):
            pass
        return match[0]

    # Markdown examples are authored text, not attachment handles. Leave even unclosed
    # blocks alone; only a matching fence at least as long as the opener ends the block.
    pieces = []
    fence = ''
    start = 0
    for marker in _FENCE_LINE.finditer(text):
        if not fence:
            pieces.append(_ATTACHMENT_LOCATION.sub(replace, text[start:marker.start()]))
            start, fence = marker.start(), marker[1]
        elif marker[1].startswith(fence) and not marker[2].strip():
            pieces.append(text[start:marker.end()])
            start, fence = marker.end(), ''
    pieces.append(text[start:] if fence else _ATTACHMENT_LOCATION.sub(replace, text[start:]))
    return ''.join(pieces)


def native_image_handles(content: list) -> list[tuple[int, int, str]]:
    """Match the last N hint lines to N images, never counting sampled video frames.

    Both native builders append the handles after the caption. Keep their part and text
    offsets so a quoted copy of the same path earlier in the caption stays untouched.
    """
    slots = []
    hints = []
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        if part.get('type') in _IMAGE_PART_TYPES:
            slots.append(True)
            continue
        text = part.get('text')
        if not isinstance(text, str):
            continue
        # Replay emits a standalone marker for each skipped image. Keep its position
        # for pairing but never report its absent pixels to vision deduplication.
        if _MARKER_RE.fullmatch(text):
            slots.append(False)
            continue
        if text.startswith('[Video frames from ') and '\n' not in text and ' | ' in text:
            break
        # Both live producers put the entire generated hint block in one text part.
        # Later API text parts are authored, even if they end in another plausible hint.
        if hints:
            continue
        offset = 0
        for line in text.split('\n'):
            if hint := _HINT_RE.match(line):
                hints.append((index, offset, hint['ref']))
            offset += len(line) + 1
    # _split_rebuilt_row only emits replay slots for an exact one-to-one match.
    # Otherwise a standalone [screenshot] can only be authored text on a live turn.
    if len(hints) != len(slots):
        live = sum(slots)
        return hints[-live:] if live else []
    return [hint for hint, present in zip(hints, slots) if present]


def shorten_attachment_notes(messages: list[dict[str, Any]]) -> None:
    """Keep the long identity path off the wire, including after context engine selection."""
    for row in messages:
        if row.get('role') != 'user':
            continue
        content = row.get('content')
        if isinstance(content, str) and 'native-inputs' in content:
            row['content'] = shorten_attachment_text(content, native_images=0 if _split_rebuilt_row(content) else None)
        elif isinstance(content, list) and any(
            isinstance(p, dict) and isinstance(p.get('text'), str) and 'native-inputs' in p['text'] for p in content
        ):
            # As in replay, don't treat a pasted handle as an attachment without its media part.
            paired = {i: start for i, start, _ in reversed(native_image_handles(content))}
            row['content'] = [
                {**part, 'text': shorten_attachment_text(part['text'], native_images=paired.get(i))}
                if isinstance(part, dict) and isinstance(part.get('text'), str) else part for i, part in enumerate(content)
            ]


_REPLAY_ROLES = ("user", "tool")
_TOOL_IMAGE_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}


def retain_tool_image(data_url: str) -> tuple[str, Optional[str]]:
    """Keep an image a tool hands the model so a turn rebuilt from the session DB can send it again.

    Commits the bytes as ``native-inputs/<sha256>/tool_<sha256[:32]><ext>`` and returns the data URL
    to send plus the ``[Image attached at: <path>]`` hint for the tool's text part. The URL is
    re-encoded from the committed file by the same ``_file_to_data_url`` the replay uses, so the live
    request and every replay carry the same bytes. Bytes that are no supported image, or a store that
    cannot be written, return the URL unchanged and no hint: the row then stays text on rebuilt turns."""
    from agent.image_routing import _file_to_data_url
    from gateway.session_ingress_media import capture_native_media, sniff_image_mime

    header, _, encoded = data_url.partition(",")
    try:
        data = base64.b64decode(encoded, validate=True) if header.lower().endswith(";base64") else b""
    except ValueError:
        data = b""
    ext = _TOOL_IMAGE_EXT.get(sniff_image_mime(data) or "")
    if ext is None:
        return data_url, None
    try:
        with tempfile.TemporaryDirectory(prefix="hermes-tool-image-") as folder:
            staged = Path(folder) / f"tool_{hashlib.sha256(data).hexdigest()[:32]}{ext}"
            staged.write_bytes(data)
            path = Path(capture_native_media([staged])[0]["path"])
    except (OSError, ValueError) as exc:
        logger.warning("image_replay: could not keep a tool image for later turns: %s", exc)
        return data_url, None
    url = _file_to_data_url(path)
    return (url, f"[Image attached at: {path}]") if url else (data_url, None)


def resolve_replay_recent_images(cfg: dict) -> int:
    """``vision.replay_recent_images`` as an int >= 0; an unusable value warns and disables replay."""
    vision = (cfg or {}).get("vision")
    raw = (vision if isinstance(vision, dict) else {}).get("replay_recent_images", DEFAULT_REPLAY_RECENT_IMAGES)
    if raw is None:
        return DEFAULT_REPLAY_RECENT_IMAGES
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    logger.warning("vision.replay_recent_images=%r is not a non-negative integer (0 = off, default %d); "
                   "not replaying earlier images", raw, DEFAULT_REPLAY_RECENT_IMAGES)
    return 0


def _saved_videos(lines: list[str]) -> list[tuple[int, int, str]]:
    """``(start, end, path)`` of each saved video in *lines*: its label and every marker that belongs to it."""
    found = []
    for i, line in enumerate(lines):
        if not (label := _VIDEO_LABEL_RE.fullmatch(line)):
            continue
        end = i + 1 + int(label["frames"])
        if lines[i + 1:end] == ["[screenshot]"] * int(label["frames"]):
            found.append((i, end + (lines[end:end + 1] == [_AUDIO_MARKER]), label["path"]))
    return found


def _split_rebuilt_row(content: str) -> Optional[list[tuple[str, Any]]]:
    """A DB-rebuilt user row as its original parts, in order: ``("text", str)`` for each text run and
    ``("image", (ref, detail, marker_line))`` per ``[screenshot]`` line, the markers pairing 1:1 in order
    with the row's ``[Image attached…]`` hints wherever the image sat (API callers put it first;
    turn-time memory/hook context follows it). A video's frame markers are not images and stay in their
    text run. ``None`` when the counts disagree (a typed marker)."""
    lines = content.split("\n")
    frames = {i for start, end, _ in _saved_videos(lines) for i in range(start, end)}
    markers = [(i, m.group("detail")) for i, line in enumerate(lines) if i not in frames and (m := _MARKER_RE.match(line))]
    hints = [m for line in lines if (m := _HINT_RE.match(line))]
    if not markers or len(hints) != len(markers):
        return None
    parts: list[tuple[str, Any]] = []
    start = 0
    for (i, detail), hint in zip(markers, hints):
        if i > start:
            parts.append(("text", "\n".join(lines[start:i])))
        parts.append(("image", (hint.group("ref") if hint.group("local") else "", detail, lines[i])))
        start = i + 1
    if start < len(lines):
        parts.append(("text", "\n".join(lines[start:])))
    return parts


def _retained_bytes(path: Path) -> Optional[bytes]:
    """This profile's own retained copy of an attachment, or None unless its bytes still match their digest."""
    from gateway.session_ingress_media import _fs, native_inputs_root

    try:
        if path.parent.parent != native_inputs_root() or _fs(path).is_symlink() or not _fs(path).is_file():
            return None
        raw = _fs(path).read_bytes()
    except OSError:
        return None
    return raw if hashlib.sha256(raw).hexdigest() == path.parent.name else None


# A write in the same clock tick as an earlier one leaves the same change time: a file this young is not kept.
_SETTLED_NS = 2_000_000_000


def _file_state(path: Path) -> Optional[tuple]:
    """What changes whenever a regular file's bytes or its accepted encodings do (the change time cannot be set
    back, unlike the modification time); None for a symlink, a directory or a missing file."""
    from agent.image_routing import _accepted_mimes
    from gateway.session_ingress_media import _fs

    try:
        st = os.lstat(_fs(path))
    except (OSError, ValueError):
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return st.st_ctime_ns, st.st_mtime_ns, st.st_size, st.st_ino, st.st_dev, st.st_mode, _accepted_mimes()


def _retained_data_url(ref: str, held: dict[str, tuple[tuple, str]]) -> Optional[str]:
    """Data URL for a retained local image this profile still holds unchanged, else ``None``. ``held`` keeps
    the ones already read, each with the file state it was read at."""
    if not ref:
        return None
    from agent.image_routing import _file_to_data_url, _read_blocked
    from gateway.session_ingress_media import native_inputs_root

    path = Path(ref)
    state = _file_state(path)
    known = held.get(ref)
    if known is not None and known[0] == state and path.parent.parent == native_inputs_root() and not _read_blocked(path):
        return known[1]
    raw = _retained_bytes(path)
    url = _file_to_data_url(path, raw) if raw is not None else None
    if url and state and time.time_ns() - state[0] > _SETTLED_NS and _file_state(path) == state:
        held[ref] = (state, url)
    return url


def replay_frontier(total: int, keep: int) -> int:
    """Oldest image slot still replayed when the request holds ``total`` images.

    The frontier moves forward only in whole batches of ``keep``: the newest ``keep`` to
    ``2 * keep - 1`` images replay, and an image that drops out stays dropped as the session
    grows. A strict newest-``keep`` window would turn one early row back into ``[screenshot]``
    text on every new photo, rewriting the cached prefix each time; this rewrites it at most once
    per ``keep`` new images. Counted by slot position (missing or changed files hold their slot),
    so a swept file never moves the frontier."""
    return (total - keep) // keep * keep if total > keep else 0


def _photo_count(content: list) -> int:
    """Images of a live row, without the sampled frames of its videos."""
    from agent.media_input import video_group_path

    count, frames = 0, False
    for part in content:
        if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
            count += not frames
        else:
            frames = video_group_path(part) is not None
    return count


def replay_recent_images(api_messages: list[dict[str, Any]], keep: int,
                         held: Optional[dict[str, tuple[tuple, str]]] = None) -> int:
    """Rebuild retained images at or after ``replay_frontier`` in place on ``api_messages`` (wire
    copies); images still live in the conversation hold slots too. Every retained tool image goes back,
    outside that window (``image_eviction_policy`` bounds them). Returns the number re-attached. ``held``
    carries the encoded files from one request of a turn to the next."""
    held = {} if held is None else held
    slots = 0
    rows: list[tuple[dict[str, Any], list[tuple[str, Any]], float]] = []
    for msg in api_messages:
        if msg.get("role") not in _REPLAY_ROLES:
            continue
        content = msg.get("content")
        if isinstance(content, list):
            slots += _photo_count(content) if msg["role"] == "user" else 0
            continue
        parts = _split_rebuilt_row(content) if isinstance(content, str) else None
        if parts is None:
            continue
        if msg["role"] == "tool":
            rows.append((msg, parts, math.inf))
            continue
        rows.append((msg, parts, slots))
        slots += sum(1 for kind, _ in parts if kind == "image")
    frontier = replay_frontier(slots, keep)
    attached = 0
    sent: set[str] = set()
    for msg, parts, slot in rows:
        rebuilt: list[dict[str, Any]] = []
        urls = 0
        for kind, value in parts:
            if kind == "text":
                rebuilt.append({"type": "text", "text": value})
                continue
            url = _retained_data_url(value[0], held) if slot >= frontier else None
            slot += 1
            sent |= {value[0]} if url else set()
            if url:
                rebuilt.append({"type": "image_url", "image_url": {"url": url, **({"detail": value[1]} if value[1] else {})}})
                urls += 1
            else:
                rebuilt.append({"type": "text", "text": value[2]})
        if urls:
            msg["content"] = rebuilt
            attached += urls
    for ref in held.keys() - sent:
        del held[ref]
    return attached


def _turn_replay_window(agent: Any) -> tuple[int, bool]:
    """User images to replay this turn (0 unless the model takes images natively) and whether the route
    also takes them inside tool results. Resolved once per turn (keyed on the turn's frozen admission
    clock and the model), not per tool-loop request."""
    provider = (getattr(agent, "provider", "") or "").strip()
    model = (getattr(agent, "model", "") or "").strip()
    base_url = (agent.base_url or "").strip()
    key = (getattr(agent, "_current_turn_timestamp", None), provider, model, base_url)
    cached = getattr(agent, "_image_replay_window", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from agent.image_routing import decide_image_input_mode
    from hermes_cli.config import load_config_readonly
    from tools.vision_tools import _accepts_tool_result_images

    cfg = load_config_readonly()
    keep = resolve_replay_recent_images(cfg)
    if keep > 0 and decide_image_input_mode(provider, model, cfg, base_url=base_url or None) != "native":
        keep = 0
    window = (keep, keep > 0 and _accepts_tool_result_images(provider, model, cfg))
    agent._image_replay_window = (key, window)
    return window


def _hint_projector():
    """Text rewriter for this profile's retained-image hint lines, or None when the host path is
    already the one the terminal sees. Resolves only the profile's own root, never a path from user text."""
    from gateway.session_ingress_media import native_inputs_root
    from terminal_backends.credential_files import to_agent_visible_cache_path

    root = str(native_inputs_root())
    visible = to_agent_visible_cache_path(root, host_spill=True)
    if visible == root:
        return None
    # Whole hint lines, not just a trailing block: DB replay can join an image-first caption and
    # the following hook context in one text part.
    pattern = re.compile(r"^\[Image attached at: " + re.escape(root)
                         + r"[/\\]([0-9a-f]{64})[/\\]([^/\\\n]+)\]$", re.MULTILINE)
    return lambda text: pattern.sub(
        lambda m: f"[Image attached at: {visible}/{m[1]}/{m[2]}]" if visible
        else "[Image attached; file unavailable in this sandbox]", text)


def _project_image_hints(api_messages: list[dict[str, Any]]) -> None:
    """Render retained image paths for tools without changing the host references used by replay.

    Covers list rows carrying an image and DB-rebuilt string rows (replay off, or the image outside
    the replay window, leave the row as text). Wire messages can still share their content lists
    and parts with canonical history, so rewritten content is always a fresh object.
    """
    project = None
    resolved = False
    for msg in api_messages:
        content = msg.get("content")
        if msg.get("role") != "user":
            continue
        if isinstance(content, str):
            if "[Image attached at: " not in content:
                continue
            if not resolved:
                project, resolved = _hint_projector(), True
            if project is None:
                return
            mapped = project(content)
            if mapped != content:
                msg["content"] = mapped
            continue
        if not isinstance(content, list):
            continue
        if not any(isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES for p in content):
            continue
        for i, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "text":
                continue
            text = part.get("text")
            if not isinstance(text, str) or "[Image attached at: " not in text:
                continue
            if not resolved:
                project, resolved = _hint_projector(), True
            if project is None:
                return
            mapped = project(text)
            if mapped != text:
                if msg["content"] is content:
                    msg["content"] = list(content)
                msg["content"][i] = {**part, "text": mapped}


def replay_for_agent(agent: Any, api_messages: list[dict[str, Any]]) -> None:
    """``build_api_messages`` hook: replay when this turn's model takes images natively, then project retained image hints."""
    _replay_native(agent, api_messages)
    _project_image_hints(api_messages)


def _replay_native(agent: Any, api_messages: list[dict[str, Any]]) -> None:
    from agent.vision_message_prep import _provider_model_key

    if not any(m.get("role") in _REPLAY_ROLES and isinstance(m.get("content"), str)
               and "[screenshot" in m["content"] for m in api_messages):
        return
    keep, tools = _turn_replay_window(agent)
    if keep <= 0:
        return
    # A route that refused list-type tool content this session would refuse the replay too.
    tools = tools and _provider_model_key(agent) not in (getattr(agent, "_no_list_tool_content_models", None) or ())
    held = getattr(agent, "_image_replay_files", None)
    if held is None:
        held = agent._image_replay_files = {}  # dropped when the turn ends (``run_conversation``)
    rows = api_messages if tools else [m for m in api_messages if m.get("role") != "tool"]
    if attached := replay_recent_images(rows, keep, held):
        logger.info("image_replay: re-attached %d earlier image(s) to the request", attached)


# ── Audio files and videos ─────────────────────────────────────────────────


def _texts(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    return [p["text"] for p in content or () if isinstance(p, dict) and isinstance(p.get("text"), str)]


def _row_text(content: Any) -> str:
    """A row's text; ``replay_recent_images`` may already have split it around its photos."""
    return "\n".join(_texts(content))


def _saved_clips(text: str, takes: dict[str, bool]) -> list[tuple[int, int, str, str, str]]:
    """``(start, end, kind, path, saved)`` line ranges of the clips a rebuilt row names, of the kinds the model
    *takes*. ``saved`` is what rebuilding the clip must read back as. Audio markers pair with the row's last
    hint lines: the generated ones follow anything the user quoted."""
    lines = text.split("\n")
    videos = _saved_videos(lines)
    grouped = {i for start, end, _ in videos for i in range(start, end)}
    markers = [i for i, line in enumerate(lines) if line == _AUDIO_MARKER and i not in grouped]
    hints = [m for line in lines if (m := _AUDIO_HINT_RE.fullmatch(line))]
    clips = [(a, b, "video", path, "\n".join(lines[a:b])) for a, b, path in videos] if takes["video"] else []
    if takes["audio"] and len(hints) >= len(markers) > 0:
        clips += [(i, i + 1, "audio", hint["path"], hint[0]) for i, hint in zip(markers, hints[-len(markers):])]
    return sorted(clips)


def _attached_in_chat(agent: Any, held: dict[str, Any]) -> frozenset[str]:
    """Paths this chat's admission records list as attached: the proof a saved label alone is not. Read once
    per turn. An agent without a store (a review fork) keeps the answer it inherited."""
    from agent.runtime_session_store import call_off_event_loop
    from agent.turn_context import _compressed_session_ids
    from session_rules.media import admission_media_references

    store, turn = getattr(agent, "persistence", None), getattr(agent, "_current_turn_timestamp", None)
    if store is None or ("attached" in held and held.get("turn") == turn):
        return held.get("attached", frozenset())
    try:  # admissions stay on the id the chat had before compression rotated it
        owner = (*_compressed_session_ids(agent), agent.session_id)[0]
        rows = call_off_event_loop(store.admissions.list, session_id=owner, pending_only=False)
        held["attached"] = frozenset(ref["path"] for row in rows for ref in admission_media_references(row.payload))
        held["turn"] = turn
    except Exception:  # the turn goes on without the clip
        logger.warning("clip replay: could not read this chat's attachments", exc_info=True)
        return frozenset()
    return held["attached"]


def _rebuild_clip(kind: str, path: str, saved: str) -> Optional[list[dict[str, Any]]]:
    """The parts the live turn sent for an attached clip, or None when they cannot be made again exactly."""
    from agent.media_input import MediaUnavailable, prepare_audio, prepare_video

    if _retained_bytes(Path(path)) is None:
        return None
    try:
        clip = prepare_audio(path) if kind == "audio" else prepare_video(
            path, include_audio="(this model does not take audio)" not in saved)
    except (MediaUnavailable, OSError):
        return None
    return clip.parts if (clip.hint if kind == "audio" else _durable_content(clip.parts)) == saved else None


def _holds_live_clip(content: Any, takes: dict[str, bool]) -> bool:
    from agent.media_input import AUDIO_PART_TYPES
    from agent.transports.video_read import _real_group_path

    return isinstance(content, list) and any(
        (takes["audio"] and isinstance(part, dict) and part.get("type") in AUDIO_PART_TYPES)
        or (takes["video"] and _real_group_path(content, i)) for i, part in enumerate(content))


def replay_newest_clips(agent: Any, api_messages: list[dict[str, Any]]) -> None:
    """``build_api_messages`` hook, after the images: on the wire copy, the newest user message that holds audio
    or video gets it back; every other saved clip the model could have taken becomes a "not visible" note."""
    from agent.audio_eviction_policy import audio_marker, video_marker
    from agent.media_input import decide_media_input_mode
    from hermes_cli.config import load_config_readonly

    users = [m for m in api_messages if m.get("role") == "user"]
    # A saved clip needs one of these literals on a line of its own, so a chat without either is not split into lines.
    if not any("[Video frames from " in text or _AUDIO_MARKER in text for m in users
               for text in _texts(m.get("content"))):
        return
    if not any(_saved_clips(_row_text(m.get("content")), {"audio": True, "video": True}) for m in users):
        return
    cfg = load_config_readonly()
    base_url = (agent.base_url or "").strip() or None
    takes = {kind: decide_media_input_mode(
        kind, (getattr(agent, "provider", "") or "").strip(), (getattr(agent, "model", "") or "").strip(), cfg,
        requested_provider=getattr(agent, "requested_provider", "") or "", api_mode=getattr(agent, "api_mode", "") or "",
        base_url=base_url,
    ) == "native" for kind in ("audio", "video")}
    held = agent.__dict__.setdefault("_clip_replay", {})
    attached = _attached_in_chat(agent, held)
    too_large = held.setdefault("too_large", set())
    earlier, held["parts"] = held.get("parts", {}), {}
    newest = True
    for msg in reversed(users):
        text = _row_text(msg.get("content"))
        live = _holds_live_clip(msg.get("content"), takes)
        clips = [] if live else _saved_clips(text, takes)
        restore = newest and any(path in attached for _, _, _, path, _ in clips)
        rebuilt: dict[str, Any] = {}
        for _, _, kind, path, saved in clips:
            parts = None
            if restore and path in attached and (*_route(agent), saved) not in too_large:
                if not earlier.get(saved) or not Path(path).is_file():  # the kept copy may have expired since
                    earlier[saved] = _rebuild_clip(kind, path, saved)
                parts = held["parts"][saved] = earlier[saved]
            rebuilt[saved] = parts or [(audio_marker if kind == "audio" else video_marker)(_NOT_VISIBLE, path)]
        if clips:
            msg["content"] = _with_clips(msg["content"], clips, rebuilt)
        newest = newest and not (live or restore)


def _route(agent: Any) -> tuple[str, ...]:
    return tuple(str(getattr(agent, a, "") or "") for a in ("provider", "model", "base_url"))


def recover_replay_too_large(agent: Any, status_code: Any, api_messages: Any) -> bool:
    """A 413 on a request that re-sent earlier clips: replace them in place with their note and leave them out on
    this route from here on. Compressing the history cannot help, because every rebuild adds them again."""
    from agent.audio_eviction_policy import audio_marker, video_marker

    held = getattr(agent, "_clip_replay", None) or {}
    dropped = False
    for saved, parts in list(held.get("parts", {}).items()) if status_code == 413 else ():
        video = _VIDEO_LABEL_RE.match(saved)
        hint = video or _AUDIO_HINT_RE.fullmatch(saved)
        if not parts or not hint:
            continue
        for msg in api_messages:
            content = msg.get("content")
            at = _find_parts(content, parts) if msg.get("role") == "user" and isinstance(content, list) else None
            if at is not None:
                note = (video_marker if video else audio_marker)(_NOT_VISIBLE, hint["path"])
                msg["content"] = [*content[:at], note, *content[at + len(parts):]]
                held["too_large"].add((*_route(agent), saved))
                held["parts"].pop(saved)
                dropped = True
                break
    return dropped


def _find_parts(content: list, parts: list[dict[str, Any]]) -> Optional[int]:
    """Where *parts* sit in *content*. Frames match by type alone: an earlier recovery may have shrunk them."""
    def key(part: Any) -> Any:
        kind = part.get("type") if isinstance(part, dict) else None
        return kind if kind in _IMAGE_PART_TYPES else (kind, part.get("text"), part.get("input_audio")) if kind else None

    want = [key(p) for p in parts]
    return next((i for i in range(len(content) - len(want) + 1) if [key(p) for p in content[i:i + len(want)]] == want), None)


def _with_clips(content: Any, clips: list, rebuilt: dict[str, list]) -> Any:
    """*content* with each clip's saved lines replaced by its rebuilt parts, or by its note in the same text."""
    line = 0
    out: list[dict[str, Any]] = []
    for part in [{"type": "text", "text": content}] if isinstance(content, str) else content:
        if not isinstance(part.get("text"), str):
            out.append(part)
            continue
        lines, run = part["text"].split("\n"), []
        done = 0
        for start, end, _, _, saved in clips:
            if not line <= start < line + len(lines):
                continue
            run += lines[done:start - line]
            done = end - line
            if rebuilt[saved][0]["type"] == "text" and len(rebuilt[saved]) == 1:
                run.append(rebuilt[saved][0]["text"])
                continue
            out += [{"type": "text", "text": "\n".join(run)}] if run else []
            out += copy.deepcopy(rebuilt[saved])
            run = []
        run += lines[done:]
        out += [{"type": "text", "text": "\n".join(run)}] if run else []
        line += len(lines)
    return out[0]["text"] if isinstance(content, str) and len(out) == 1 else out
