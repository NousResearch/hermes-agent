"""Media helpers of the platform base: per-attachment inlining flags, and cutting MEDIA tags out of a reply."""
import re
from typing import Optional

from gateway.platforms.event import MessageEvent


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
