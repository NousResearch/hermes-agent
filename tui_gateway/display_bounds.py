"""Display-only bounds. Never write these projections back to model history."""
import re
from typing import Any

MAX_INLINE_IMAGE = 262144
MAX_MESSAGE_IMAGES = 1048576
WITHHELD_IMAGE = "[image preview withheld: display size limit; original preserved in session history]"
_DATA_IMAGE_HEADER = re.compile(r"data:image/[\w.+-]+;base64,", re.IGNORECASE)
_B64_CHUNK = re.compile(r"[A-Za-z0-9+/=]+")
_HSPACE = re.compile(r"[ \t]+")
# Continuation bounds: a long single-line URI (>128 chars) won't swallow a short word on the next
# line ("<uri>\nDone"), and same-line spaces only join base64-length chunks ("check <uri> now").
_MAX_WRAPPED_LINE = 128
_MIN_INLINE_WRAP_TOKEN = 32
_PROMPT_METADATA_KEYS = frozenset({"withheld_prompt", "typed_ask", "job_prompt"})


def _scan_data_image_end(text: str, start: int) -> int:
    """End offset of a single-line or MIME-wrapped base64 body at ``start`` (linear, no backtracking)."""
    n = len(text)
    first = _B64_CHUNK.match(text, start)
    end = first.end() if first else start
    first_len = end - start
    wrapped = False
    while end < n:
        ws = _HSPACE.match(text, end)
        ws_end = ws.end() if ws else end
        if ws_end == n:
            break
        if text[ws_end] in "\r\n":
            pos = ws_end + (2 if text[ws_end:ws_end + 2] == "\r\n" else 1)
            indent = _HSPACE.match(text, pos)
            if indent:
                pos = indent.end()
            chunk = _B64_CHUNK.match(text, pos)
            if not chunk:
                break
            tail = _HSPACE.match(text, chunk.end())
            next_pos = tail.end() if tail else chunk.end()
            if next_pos < n and text[next_pos] not in "\r\n":
                break
            if not wrapped and first_len > _MAX_WRAPPED_LINE and (chunk.end() - pos) < _MIN_INLINE_WRAP_TOKEN:
                break
            end = next_pos
            wrapped = True
        elif ws_end > end:
            chunk = _B64_CHUNK.match(text, ws_end)
            if not chunk or (chunk.end() - ws_end) < _MIN_INLINE_WRAP_TOKEN:
                break
            if chunk.end() < n and text[chunk.end()] not in " \t\r\n":
                break
            end = chunk.end()
            wrapped = True
        else:
            break
    return end


def bounded_display_text(text: str) -> str:
    """Withhold inline ``data:image`` URIs over the per-image cap or the message's remaining budget.

    Runs on one message's flattened display text, so the budget spans every image part. Originals stay in
    session storage; nothing is decoded, written or fetched. Resuming a session full of native-vision
    screenshots otherwise ships multi-megabyte strings to Desktop and can freeze the renderer.
    """
    match = _DATA_IMAGE_HEADER.search(text)
    if match is None:
        return text
    budget = MAX_MESSAGE_IMAGES
    out: list[str] = []
    cursor = 0
    while match is not None:
        body_start = match.end()
        end = _scan_data_image_end(text, body_start)
        if end == body_start:
            match = _DATA_IMAGE_HEADER.search(text, body_start)
            continue
        out.append(text[cursor:match.start()])
        size = end - match.start()
        if size > MAX_INLINE_IMAGE or size > budget:
            out.append(WITHHELD_IMAGE)
        else:
            budget -= size
            out.append(text[match.start():end])
        cursor = end
        match = _DATA_IMAGE_HEADER.search(text, cursor)
    out.append(text[cursor:])
    return "".join(out)


def bounded_display_metadata(metadata: Any) -> Any:
    """Return a copy of ``metadata`` with string prompt mirrors bounded; stored rows stay untouched."""
    if not isinstance(metadata, dict):
        return metadata
    from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY  # model-only speech, never displayed
    return {
        key: bounded_display_text(value) if key in _PROMPT_METADATA_KEYS and isinstance(value, str) else value
        for key, value in metadata.items() if key != VOICE_TRANSCRIPT_METADATA_KEY
    }
