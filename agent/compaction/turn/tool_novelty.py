"""The lines of tool output that identify its content, for the turn's convergence guard.

``_normalized_lines`` unwraps transport envelopes and drops what names the call rather than its output, so a
repeated read yields the lines the first one did. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any

# Lines shorter than this (braces, blank-ish rows) carry no identity.
MIN_LINE_CHARS = 8

_JSON = json.JSONDecoder()
_VOLATILE_JSON_KEYS = frozenset({"screenshot_path"})
# Path tokens end at whitespace or quotes. Scanning token by token keeps masking linear: a single
# backtracking pattern over a long unspaced (CJK) summary was cubic.
_PATH_TOKEN_SEPARATORS_RE = re.compile(r"([\s\"']+)")
_SCREENSHOT_WORD_RE = re.compile("screenshot", re.IGNORECASE)
_PNG_SUFFIX_RE = re.compile(r"\.png", re.IGNORECASE)
_BYTE_IDENTICAL_NOTE_PREFIX = "[hermes note: this result is byte-identical"


def _mask_screenshot_token(token: str) -> str:
    word = _SCREENSHOT_WORD_RE.search(token)
    if word is None:
        return token
    end = -1
    for png in _PNG_SUFFIX_RE.finditer(token, word.end()):
        end = png.end()
    return token if end < 0 else "<screenshot>" + token[end:]


def _mask_screenshot_paths(text: str) -> str:
    """Replace each path token naming a ``*screenshot*.png`` with ``<screenshot>`` (the generated
    path identifies the capture, not its content)."""
    if _SCREENSHOT_WORD_RE.search(text) is None:
        return text
    return "".join(
        part if index % 2 else _mask_screenshot_token(part)
        for index, part in enumerate(_PATH_TOKEN_SEPARATORS_RE.split(text))
    )


def _string_leaves(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in _VOLATILE_JSON_KEYS:
                continue
            if isinstance(item, str):
                cleaned = _mask_screenshot_paths(item) if key == "summary" else item
                yield f"{key}: {cleaned}" if len(cleaned) < MIN_LINE_CHARS else cleaned
            elif isinstance(item, (int, float, bool)):
                yield f"{key}: {item}"
            else:
                yield from _string_leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_leaves(item)


def _strip_envelopes(text: str) -> str:
    if text.startswith('<untrusted_tool_result source="'):
        _, separator, payload = text.partition("\n\n")
        if separator:
            text = payload.removesuffix("\n</untrusted_tool_result>")
    if text.startswith("<persisted-output>\n"):
        # The archive path identifies the call, not the output.
        header, marker, rest = text.partition("\nFull output saved to: ")
        if marker:
            text = header + "\n" + rest.partition("\n")[2]
    return text


def _image_part_identity(part: dict[str, Any]) -> str:
    img = part.get("image_url")
    url = img.get("url") if isinstance(img, dict) else img
    if isinstance(url, str) and url:
        digest = hashlib.blake2b(url.encode("utf-8", "replace"), digest_size=12).hexdigest()
        return f"image_url:{digest}"
    return ""


def _part_text(part: Any) -> Iterable[str]:
    """The text of one part of a multimodal tool row; an image is named by its content."""
    if not isinstance(part, dict):
        return
    if part.get("type") != "image_url":
        yield from _tool_text(str(part.get("text") or ""))
    elif identity := _image_part_identity(part):
        yield identity


def _is_refusal_stub(value: Any) -> bool:
    """A guardrail refusal or repeat-read stub: it carries no tool output."""
    return isinstance(value, dict) and (
        value.get("guardrail_refusal") is True
        or (value.get("dedup") is True and value.get("content_returned") is False)
    )


def _is_byte_identical_note(text: str) -> bool:
    return text.lstrip().lower().startswith(_BYTE_IDENTICAL_NOTE_PREFIX)


def _tool_text(content: Any) -> Iterable[str]:
    """The text a tool row carries: unwrap transport envelopes, ignore repeat-read/guardrail
    refusal stubs, decode leading JSON, and preserve image part identities."""
    if isinstance(content, list):  # multimodal parts
        for part in content:
            yield from _part_text(part)
        return
    text = _strip_envelopes(content if isinstance(content, str) else "")
    if _is_byte_identical_note(text):
        return
    if text[:1] in ("{", "["):
        try:
            value, end = _JSON.raw_decode(text)
        except ValueError:
            value, end = None, 0
        if _is_refusal_stub(value):
            return
        yield from _string_leaves(value)
        text = text[end:]
    if not _is_byte_identical_note(text):
        yield text


def _normalized_lines(content: Any) -> Iterable[str]:
    for text in _tool_text(content):
        for raw in text.splitlines():
            line = " ".join(raw.split())
            if len(line) >= MIN_LINE_CHARS:
                yield line
