"""Media helpers of the platform base: per-attachment inlining flags, cutting MEDIA tags out of a reply,
and the outcome of an outbound image batch."""
import os
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

from gateway.platforms.event import MessageEvent

if TYPE_CHECKING:
    from gateway.platforms.base import SendResult


def pad_inline_flags(event: MessageEvent) -> list[Optional[bool]]:
    """Represent unspecified legacy flags as None before appending or filtering media."""
    flags = list(getattr(event, "media_text_inlined", []) or [])
    return flags + [None] * (len(event.media_urls) - len(flags))


_MEDIA_LINK_OPEN_RE = re.compile(r"(!?\[)((?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]\([ \t]*\Z")
_MEDIA_LINK_CLOSE_RE = re.compile(r'(?:[ \t]+"[^"\n]*")?[ \t]*\)')


def media_link_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """What to delete around a tag a model wrote as a link target: ``[label](MEDIA:/path)`` leaves its
    label, ``![alt](MEDIA:/path)`` leaves nothing. Without this the text keeps ``[label]()``."""
    line = text.rfind("\n", 0, start) + 1
    opened, closed = _MEDIA_LINK_OPEN_RE.search(text[line:start]), _MEDIA_LINK_CLOSE_RE.match(text, end)
    if not opened or not closed:
        return [(start, end)]
    if opened.group(1) == "![":
        return [(line + opened.start(), closed.end())]
    return [(line + opened.start(), line + opened.end(1)), (line + opened.end(2), closed.end())]


_ROOTED = r"(?:~/|/|[A-Za-z]:[/\\])"
_TAG_QUOTE_RE = re.compile(r"MEDIA:\s*([`\"']?)", re.IGNORECASE)
_NEXT_BARE_RE = re.compile(rf"[ \t]*,[ \t]*(?={_ROOTED})")
_NEXT_QUOTED_RE = {q: re.compile(rf"[ \t]*,?[ \t]*(?=({q}{_ROOTED}[^{q}\n]+{q}))") for q in "`\"'"}
_LIST_END_RE = re.compile(r"[ \t]*(?:$|[.!?](?:\s|$))")


def _listed_path(line: str) -> Optional[tuple[int, str, bool]]:
    """``(end, path, known extension)`` of the file ``line`` opens with, read and checked as a tag's path is."""
    from gateway.platforms import base

    tag = f"MEDIA:{line}"
    if (known := base.MEDIA_TAG_CLEANUP_RE.match(tag)) and base.validate_media_delivery_path(known["path"]):
        return known.end("path") - 6, os.path.expanduser(base._normalize_media_tag_path(known["path"])), True
    return next(((end - 6, path, False) for match, path, end in base._extensionless_media_matches(tag)
                 if not match.start()), None)


def listed_media_tags(text: str, tags: list[tuple[tuple[int, int], str]]) -> list[tuple[tuple[int, int], str]]:
    """``tags`` plus the files listed behind one keyword (``MEDIA:"/a b.png" "/c.png"``, ``MEDIA:/a.png, /b.png``).

    A listed file is quoted like the first one, or bare after a comma, and must be deliverable. A bare ``.py``
    counts only where the list goes on or its sentence ends: prose can name one."""
    found = []
    for (start, end), path in tags:
        found.append(((start, end), path))
        opened = _TAG_QUOTE_RE.search(text, start)
        separator = _NEXT_QUOTED_RE[opened[1]] if opened and opened[1] else _NEXT_BARE_RE
        while gap := separator.match(text, end):
            line = gap[1] if gap.lastindex else text[gap.end():].split("\n", 1)[0]
            listed = _listed_path(line)
            if gap.lastindex:
                stop = gap.end(1)  # a quoted path that cannot be sent stays as text, the next one still counts
            elif listed and (listed[2] or separator.match(line, listed[0]) or _LIST_END_RE.match(line, listed[0])):
                stop = gap.end() + listed[0]
            else:
                break
            if listed:
                found.append(((end, stop), listed[1]))
            end = stop
    return found


def delete_spans(text: str, spans: list) -> str:
    """Delete ``spans`` from ``text``, merging overlapping/nested ones first so multi-pattern
    matches over the same tag never double-delete adjacent text."""
    if not spans:
        return text
    merged: list = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    chars = list(text)
    for start, end in reversed(merged):
        del chars[start:end]
    return "".join(chars)


def image_batch_outcome(results: "Sequence[SendResult]") -> dict[str, Any]:
    """``SendResult`` fields for images sent one by one. ``link_fallback``: no image landed, but a
    link or failure notice reached the chat. A lost receipt (``raw_response["ambiguous"]``, relay)
    marks the whole batch, so callers treat it as unverified rather than confirmed."""
    raws = [r.raw_response if isinstance(r.raw_response, dict) else {} for r in results]
    delivered = any(r.success and not r.link_fallback for r in results)
    shown = any(r.success for r in results) or any(raw.get("failure_notice_sent") for raw in raws)
    return {
        "success": delivered,
        "error": None if delivered else "all images failed to send",
        "link_fallback": shown and not delivered,
        "raw_response": {"ambiguous": True} if any(raw.get("ambiguous") for raw in raws) else None,
    }
