"""Neutralize raw LLM control/sentinel tokens and bare role-framing markers.

Pure text transforms with zero I/O, zero env reads, and zero import-time side
effects. Used at tool-input, tool-result, session-replay, and persistent-memory
boundaries (issue #174230) so untrusted text cannot masquerade as chat-template
delimiters, reasoning tags, tool-call envelopes, or standalone role headers.

Replacement strategy:
- Raw sentinel tokens (``<|im_start|>``, ``<|im_end|>``, ``<|endoftext|>``,
  Harmony ``<|start|>``..``<|constrain|>``, Llama ``<|eot_id|>``/``<|*_id|>``,
  DeepSeek fullwidth ``<｜...｜>`` / ``<｜DSML｜...>``, and ``<think>`` /
  ``</think>`` / ``<tool_call>`` / ``</tool_call>``) have their outer angle
  brackets replaced with square brackets (``[|im_start|]``, ``[think]``,
  ``[｜DSML｜...]``).
- Square-bracket substitution avoids invisible Unicode ``Cf`` characters (which
  strict threat scanners flag and providers strip before reserved-token checks),
  stays valid inside JSON-encoded tool payloads without breaking escaping,
  survives ASCII-only fallback encoding, and stays human-readable.
- Standalone bare role-marker lines in persistent memory (``user``,
  ``assistant:``, ``SYSTEM``, ...) outside Markdown code fences are prefixed
  with a blockquote marker (``> ``) so they cannot mimic active role turns
  while pre-existing fenced code blocks remain verbatim.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Bounded token grammar:
# 1) ASCII pipe-delimited sentinels (<|im_start|>, <|im_end|>, <|endoftext|>,
#    Harmony <|start|>..<|constrain|>, Llama <|eot_id|>/<|begin_of_text|>, etc.)
# 2) DeepSeek fullwidth-pipe sentinels (<｜begin▁of▁sentence｜>, <｜User｜>,
#    <｜Assistant｜>, <｜DSML｜function_calls>, </｜DSML｜function_calls>,
#    <｜DSML｜invoke name="...">, etc.)
# 3) Inline reasoning and tool-call XML tags (<think>, </think>, <tool_call>, </tool_call>)
_CONTROL_MARKER_PATTERN = (
    r"<\|/?[A-Za-z][A-Za-z0-9_.:-]{0,63}\|>"
    r"|</?\uFF5C[^\uFF5C\n\r<>]{1,64}\uFF5C(?:[^<>\n\r]{0,128})?>"
    r"|</?(?:think|tool_call)>"
)
_CONTROL_MARKER_RE = re.compile(_CONTROL_MARKER_PATTERN, re.IGNORECASE)
_LEADING_SENTINELS_RE = re.compile(rf"^(?:\s*(?:{_CONTROL_MARKER_PATTERN})\s*)+", re.IGNORECASE)

# Standalone bare role-framing line outside a fenced code block (e.g. `user`, `assistant:`, `SYSTEM`).
_BARE_ROLE_LINE_RE = re.compile(
    r"^([ \t]*)(?:system|user|assistant|developer|tool|human|model)[ \t]*:?[ \t]*$",
    re.IGNORECASE,
)

# CommonMark fenced code block openers/closers (0-3 leading spaces, 3+ backticks or tildes).
_FENCE_OPEN_BACKTICK_RE = re.compile(r"^[ \t]{0,3}(`{3,})[^`]*$")
_FENCE_OPEN_TILDE_RE = re.compile(r"^[ \t]{0,3}(~{3,}).*$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$")

_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
# Two passes suffice for any nested ASCII-inside-DeepSeek token; 4 adds safety margin while staying O(n).
_MAX_NEUTRALIZE_PASSES = 4


def _has_format_controls(text: str) -> bool:
    """True when ``text`` contains any Unicode format-control character (category ``Cf``)."""
    if text.isascii():
        return False
    return any(unicodedata.category(ch) == "Cf" for ch in set(text) if ch > "\x7f")


def _bracket_token(token: str) -> str:
    """Rewrite outer ``<`` / ``>`` delimiters of a matched sentinel to ``[`` / ``]``."""
    return f"[{token[1:-1]}]"


def _neutralize_once(text: str) -> str:
    """Single-pass neutralization, projecting through Unicode ``Cf`` format controls when present."""
    if not _has_format_controls(text):
        return _CONTROL_MARKER_RE.sub(lambda m: _bracket_token(m.group(0)), text)
    original_positions = [i for i, ch in enumerate(text) if unicodedata.category(ch) != "Cf"]
    if not original_positions:
        return text
    visible = "".join(text[i] for i in original_positions)
    out: list[str] = []
    cursor = 0
    matched = False
    for match in _CONTROL_MARKER_RE.finditer(visible):
        matched = True
        start = original_positions[match.start()]
        end = original_positions[match.end() - 1] + 1
        out.append(text[cursor:start])
        out.append(_bracket_token(match.group(0)))
        cursor = end
    if not matched:
        return text
    out.append(text[cursor:])
    return "".join(out)


def neutralize_control_markers(text: str) -> str:
    """Neutralize all raw LLM sentinel/control tokens in ``text`` (idempotent).

    Leaves normal code, Markdown, HTML/XML tags, JSON syntax, and line-number
    prefixes (e.g. ``1|line``) untouched.
    """
    if not isinstance(text, str) or not text or "<" not in text:
        return text
    current = text
    for _ in range(_MAX_NEUTRALIZE_PASSES):
        updated = _neutralize_once(current)
        if updated == current:
            return current
        current = updated
        if "<" not in current:
            return current
    return current


def contains_control_marker(text: str) -> bool:
    """True if ``text`` contains any raw (un-neutralized) LLM control marker."""
    if not isinstance(text, str) or not text or "<" not in text:
        return False
    return neutralize_control_markers(text) != text


def neutralize_tool_result_content(content: Any) -> Any:
    """Neutralize raw control markers in a tool result's string or multimodal text parts."""
    if isinstance(content, str):
        return neutralize_control_markers(content)
    if isinstance(content, list):
        changed = False
        rebuilt: list[Any] = []
        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") in _TEXT_PART_TYPES
                and isinstance(item.get("text"), str)
            ):
                clean = neutralize_control_markers(item["text"])
                if clean != item["text"]:
                    rebuilt.append({**item, "text": clean})
                    changed = True
                    continue
            rebuilt.append(item)
        return rebuilt if changed else content
    return content


def _strip_leading_once(text: str) -> str:
    if not _has_format_controls(text):
        match = _LEADING_SENTINELS_RE.match(text)
        return text[match.end():] if match is not None else text
    original_positions = [i for i, ch in enumerate(text) if unicodedata.category(ch) != "Cf"]
    if not original_positions:
        return text
    visible = "".join(text[i] for i in original_positions)
    match = _LEADING_SENTINELS_RE.match(visible)
    if match is None:
        return text
    if match.end() >= len(original_positions):
        return ""
    return text[original_positions[match.end()]:]


def strip_leading_control_sentinels(text: str) -> str:
    """Strip leaked leading LLM sentinel tokens from a tool input string (idempotent).

    Only strips sentinels at the start of the string (plus whitespace separating
    those leading sentinels from the actual payload). Normal commands, leading
    indentation without a sentinel, and mid-string or quoted sentinels are left
    untouched.
    """
    if not isinstance(text, str) or not text or "<" not in text:
        return text
    current = text
    for _ in range(_MAX_NEUTRALIZE_PASSES):
        updated = _strip_leading_once(current)
        if updated == current:
            return current
        current = updated
        if not current or "<" not in current:
            return current
    return current


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith(("\n", "\r")):
        return line[:-1], line[-1]
    return line, ""


def _fence_opener(body: str) -> tuple[str, int] | None:
    match = _FENCE_OPEN_BACKTICK_RE.match(body) or _FENCE_OPEN_TILDE_RE.match(body)
    if match is None:
        return None
    marker = match.group(1)
    return marker[0], len(marker)


def _is_fence_closer(body: str, fence_char: str, fence_len: int) -> bool:
    match = _FENCE_CLOSE_RE.match(body)
    if match is None:
        return False
    marker = match.group(1)
    return marker[0] == fence_char and len(marker) >= fence_len


def neutralize_memory_entry(text: str) -> str:
    """Neutralize control tokens everywhere and contain bare role-marker lines outside code fences.

    Raw sentinel tokens are neutralized everywhere (tokenizers interpret them
    even inside Markdown code fences). Standalone bare role-marker lines
    (``user``, ``assistant:``, ``SYSTEM``, ...) outside fenced code blocks are
    blockquote-prefixed (``> ``) so they cannot mimic conversation role turns,
    while pre-existing fenced code blocks are preserved verbatim. Idempotent.
    """
    if not isinstance(text, str) or not text:
        return text
    neutralized = neutralize_control_markers(text)
    fence_char: str | None = None
    fence_len = 0
    out: list[str] = []
    for line in neutralized.splitlines(keepends=True):
        body, ending = _split_line_ending(line)
        if fence_char is not None:
            if _is_fence_closer(body, fence_char, fence_len):
                fence_char, fence_len = None, 0
            out.append(line)
            continue
        opener = _fence_opener(body)
        if opener is not None:
            fence_char, fence_len = opener
            out.append(line)
            continue
        role_match = _BARE_ROLE_LINE_RE.match(body)
        if role_match is not None:
            indent = role_match.group(1)
            out.append(f"{indent}> {body[len(indent):]}{ending}")
            continue
        out.append(line)
    return "".join(out)


__all__ = [
    "contains_control_marker",
    "neutralize_control_markers",
    "neutralize_memory_entry",
    "neutralize_tool_result_content",
    "strip_leading_control_sentinels",
]
