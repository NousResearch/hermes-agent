"""Marks text of a user message that is shaped like Hermes' recalled-memory block as quoted.

A module of its own: a TUI or CLI started before ``hermes update`` may hold the old ``agent.memory_context`` while the
modules that call this load from disk.
"""

from __future__ import annotations

import re

_TAG_RE = re.compile(r"<\s{0,8}(/?)\s{0,8}memory-context\s{0,8}>", re.IGNORECASE)
_TAG_LINE_RE = re.compile(rf"(?:^|[\r\n])[ \t>]*{_TAG_RE.pattern}", re.IGNORECASE)
_NOTE_LEAD_RE = re.compile(r"\[System note:\s*(?=The following is recalled memory context\b)", re.IGNORECASE)
QUOTED_NOTE_LEAD = "[Quoted in the message, not recalled by Hermes: "


def relabel_imitated_memory_block(text: str) -> str:
    """``text`` of a user message with a block shaped like the recalled-memory one marked as quoted.

    Recalled memory rides inside the user turn, so the model cannot tell the real block from one that arrived in
    the message (a webhook payload, a paste). Only the tag names and the note's lead change; no word is dropped.
    A message that only mentions a tag inside a line stays as typed. An open/close pair, the note, or a tag that
    starts a line (also in a ``>`` quote, also with text after it) counts as a block, and then every tag is
    renamed, so none is left to pair with the real block that follows."""
    text, notes = _NOTE_LEAD_RE.subn(QUOTED_NOTE_LEAD, text)
    slashes = "".join(m[1] or "<" for m in _TAG_RE.finditer(text))
    if notes or "</" in slashes or _TAG_LINE_RE.search(text):
        text = _TAG_RE.sub(r"<\1quoted-memory-context>", text)
    return text
