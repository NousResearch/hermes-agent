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

# Horizontal whitespace: ASCII tab + all Unicode Zs (Space_Separator) characters.
_HWS = r"[\t\u0020\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"

# Standalone bare role-framing line outside a closed fenced code block (e.g. `user`, `assistant:`, `SYSTEM`).
_BARE_ROLE_LINE_RE = re.compile(
    rf"^({_HWS}*)(?:system|user|assistant|developer|tool|human|model){_HWS}*:?{_HWS}*$",
    re.IGNORECASE,
)

# V4A patch file headers whose path operands must be stripped of leaked leading sentinels.
_V4A_SINGLE_PATH_HEADER_RE = re.compile(
    r"^(\*\*\*\s*(?:(?:Update|Add|Delete)\s+File|Move\s+to):\s*)(.+)$",
    re.MULTILINE,
)
_V4A_MOVE_PAIR_HEADER_RE = re.compile(
    r"^(\*\*\*\s*Move\s+File:\s*)(.+?)(\s*->\s*)(.+)$",
    re.MULTILINE,
)

# CommonMark fenced code block openers/closers (0-3 leading spaces, 3+ backticks or tildes).
_FENCE_OPEN_BACKTICK_RE = re.compile(r"^[ \t]{0,3}(`{3,})[^`]*$")
_FENCE_OPEN_TILDE_RE = re.compile(r"^[ \t]{0,3}(~{3,}).*$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$")

# Single-character line endings split by Python's str.splitlines(keepends=True) (plus "\r\n").
_SINGLE_CHAR_LINE_ENDINGS = (
    "\n",
    "\r",
    "\x0b",
    "\x0c",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x85",
    "\u2028",
    "\u2029",
)

_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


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

    Leaves normal code, Markdown, normal HTML/XML tags other than
    ``<think>``/``<tool_call>``, JSON syntax, and line-number prefixes
    (e.g. ``1|line``) untouched.
    """
    if not isinstance(text, str) or not text or "<" not in text:
        return text
    current = text
    # Each productive pass strictly decreases the count of '<' by at least 1,
    # guaranteeing O(n) termination at the true fixed point for arbitrary nesting depth.
    for _ in range(text.count("<") + 1):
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
    # Each productive pass removes at least one '<' sentinel, guaranteeing
    # O(n) convergence to the true fixed point for arbitrary stacking/nesting depth.
    for _ in range(text.count("<") + 1):
        updated = _strip_leading_once(current)
        if updated == current:
            return current
        current = updated
        if not current or "<" not in current:
            return current
    return current


def _strip_v4a_header_path(raw: str) -> str:
    if raw.endswith("\r"):
        return strip_leading_control_sentinels(raw[:-1]) + "\r"
    return strip_leading_control_sentinels(raw)


def strip_leading_sentinels_from_v4a_patch(patch: str) -> str:
    """Strip leaked leading LLM sentinels from V4A patch headers (idempotent).

    Sanitizes leading sentinels before ``*** Begin Patch`` as well as the path
    operands of ``*** Add File:``, ``*** Update File:``, ``*** Delete File:``,
    ``*** Move to:``, and both endpoints of ``*** Move File: src -> dst``.
    Hunk body lines (``+``, ``-``, `` ``, ``@@``) are left untouched.
    """
    if not isinstance(patch, str) or not patch or "<" not in patch:
        return patch
    cleaned = strip_leading_control_sentinels(patch)
    cleaned = _V4A_SINGLE_PATH_HEADER_RE.sub(
        lambda m: f"{m.group(1)}{_strip_v4a_header_path(m.group(2))}",
        cleaned,
    )
    return _V4A_MOVE_PAIR_HEADER_RE.sub(
        lambda m: (
            f"{m.group(1)}{_strip_v4a_header_path(m.group(2))}"
            f"{m.group(3)}{_strip_v4a_header_path(m.group(4))}"
        ),
        cleaned,
    )


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith(_SINGLE_CHAR_LINE_ENDINGS):
        return line[:-1], line[-1]
    return line, ""


def _fence_opener(body: str) -> tuple[str, int] | None:
    match = _FENCE_OPEN_BACKTICK_RE.match(body) or _FENCE_OPEN_TILDE_RE.match(body)
    if match is None:
        return None
    marker = match.group(1)
    return marker[0], len(marker)


def _fence_closer(body: str) -> tuple[str, int] | None:
    match = _FENCE_CLOSE_RE.match(body)
    if match is None:
        return None
    marker = match.group(1)
    return marker[0], len(marker)


def _find_fence_closer(
    closers: list[tuple[str, int] | None], start: int, fence_char: str, fence_len: int
) -> int:
    for j in range(start, len(closers)):
        closer = closers[j]
        if closer is not None and closer[0] == fence_char and closer[1] >= fence_len:
            return j
    return -1


def _closed_fence_line_mask(bodies: list[str]) -> list[bool]:
    """Return a per-line mask that is True only inside properly closed CommonMark fences."""
    n = len(bodies)
    in_closed = [False] * n
    closers = [_fence_closer(body) for body in bodies]
    suffix_max: dict[str, list[int]] = {"`": [0] * (n + 1), "~": [0] * (n + 1)}
    for idx in range(n - 1, -1, -1):
        closer = closers[idx]
        for ch in ("`", "~"):
            cur = closer[1] if closer is not None and closer[0] == ch else 0
            suffix_max[ch][idx] = max(suffix_max[ch][idx + 1], cur)
    i = 0
    while i < n:
        opener = _fence_opener(bodies[i])
        if opener is None or suffix_max[opener[0]][i + 1] < opener[1]:
            i += 1
            continue
        fchar, flen = opener
        close_idx = _find_fence_closer(closers, i + 1, fchar, flen)
        if close_idx < 0:
            i += 1
            continue
        in_closed[i : close_idx + 1] = [True] * (close_idx - i + 1)
        i = close_idx + 1
    return in_closed


def neutralize_memory_entry(text: str) -> str:
    """Neutralize control tokens everywhere and contain bare role-marker lines outside closed code fences.

    Raw sentinel tokens are neutralized everywhere (tokenizers interpret them
    even inside Markdown code fences). Standalone bare role-marker lines
    (``user``, ``assistant:``, ``SYSTEM``, ...) outside properly closed
    CommonMark fenced code blocks are blockquote-prefixed (``> ``) so they
    cannot mimic conversation role turns, while closed fenced code blocks are
    preserved verbatim. Unclosed fence openers are treated as normal text so
    an injected opener cannot hide subsequent bare role lines. Idempotent.
    """
    if not isinstance(text, str) or not text:
        return text
    neutralized = neutralize_control_markers(text)
    lines = neutralized.splitlines(keepends=True)
    parts = [_split_line_ending(line) for line in lines]
    in_closed_fence = _closed_fence_line_mask([body for body, _ in parts])
    out: list[str] = []
    for line, (body, ending), is_fenced in zip(lines, parts, in_closed_fence):
        if not is_fenced:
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
    "strip_leading_sentinels_from_v4a_patch",
]
