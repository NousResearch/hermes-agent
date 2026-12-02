"""Turn markdown-ish bot replies into speakable sentences. The original text is never changed.

Drops (never spoken): code blocks, URLs, file paths, emoji, images. Converts: headings to
plain text, bullet items to sentences, table rows to short sentences. Long sentences are
split for sentence-level generation. A user dictionary (word -> reading) is applied last.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

MAX_SENTENCE_CHARS = 120

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL_RE = re.compile(r"https?://\S+")
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s「」『』()（）]+")
_UNIX_PATH_RE = re.compile(r"(?<![\w/~])(?:~/|\./)?(?:[\w.-]+/){1,}[\w.-]+")
_EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff\U00002b00-\U00002bff"
    "\U0001f900-\U0001f9ff\U0000fe00-\U0000fe0f\U0000200d]",
    re.UNICODE,
)
_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")
_TABLE_SEP_RE = re.compile(r"^[\s:|-]+$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_BOLD_ITALIC_RE = re.compile(r"\*{1,3}([^*]+)\*{1,3}|_{1,3}([^_]+)_{1,3}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")


def _split_long(sentence: str) -> list[str]:
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return [sentence]
    chunks: list[str] = []
    for piece in re.split(r"(?<=[、,])", sentence):
        while len(piece) > MAX_SENTENCE_CHARS:
            chunks.append(piece[:MAX_SENTENCE_CHARS])
            piece = piece[MAX_SENTENCE_CHARS:]
        if piece:
            chunks.append(piece)
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(merged[-1]) + len(chunk) <= MAX_SENTENCE_CHARS:
            merged[-1] += chunk
        else:
            merged.append(chunk)
    return merged


def split_sentences(lines: Iterable[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            sentence = sentence.strip()
            if sentence:
                out.extend(_split_long(sentence))
    return out


def _convert_tables(lines: list[str]) -> list[str]:
    converted: list[str] = []
    headers: list[str] = []
    for line in lines:
        row = _TABLE_ROW_RE.match(line)
        if row is None:
            converted.append(line)
            continue
        cells = [c.strip() for c in row.group(1).split("|")]
        if _TABLE_SEP_RE.match(line) or all(not c for c in cells):
            continue
        if (
            all(not _TABLE_SEP_RE.match(c) for c in cells)
            and len(cells) > 1
            and not headers
        ):
            headers = cells  # first row is the header line
            continue
        if headers and len(cells) == len(headers):
            converted.append(
                "、".join(f"{h}は{c}" for h, c in zip(headers, cells) if c) + "。"
            )
        else:
            converted.append("、".join(c for c in cells if c) + "。")
    return converted


def shape_text(raw: str, dictionary: dict[str, str] | None = None) -> list[str]:
    text = _CODE_FENCE_RE.sub("", raw or "")
    text = _IMAGE_RE.sub("", text)
    text = _URL_RE.sub("", text)
    text = _WINDOWS_PATH_RE.sub("", text)
    text = _UNIX_PATH_RE.sub("", text)
    text = _EMOJI_RE.sub("", text)
    text = _HEADING_RE.sub("", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _BOLD_ITALIC_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)

    lines = [_LIST_ITEM_RE.sub("", line) for line in text.splitlines()]
    lines = _convert_tables(lines)
    sentences = split_sentences(lines)
    if dictionary:
        sentences = apply_dictionary(sentences, dictionary)
    return sentences


def apply_dictionary(sentences: list[str], dictionary: dict[str, str]) -> list[str]:
    words = sorted(dictionary, key=len, reverse=True)
    out = []
    for sentence in sentences:
        for word in words:
            sentence = sentence.replace(word, dictionary[word])
        out.append(sentence)
    return out
