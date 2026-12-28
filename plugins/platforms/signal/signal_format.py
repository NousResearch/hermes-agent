"""Shared Signal formatting helpers: Markdown → Signal native formatting lives here so both the live
adapter and the standalone send paths emit the same bodyRanges."""

from __future__ import annotations

import re

from gateway.platforms.helpers import fence_markdown_tables, split_fenced

# Signal has no fixed-width client area; this budgets for a phone screen in the app's
# monospace face. Tables wider than this fall back to fence_markdown_tables()'s
# vertical Key: value rendering rather than soft-wrapping mid-cell.
_TABLE_WIDTH = 40

# Any fence length (CommonMark): code_fence() wraps a command that contains ``` in a longer run,
# and a ``` inside it must not close the block.
_CODE_BLOCK_RE = re.compile(r"(`{3,})[a-zA-Z0-9_+-]*\n?(.*?)\1(?!`)", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_INLINE_PATTERNS = [
    # First match wins and spans never nest. Inline code goes first so its text stays verbatim; an
    # enclosing pair then loses ("**run `x`**" keeps its asterisks, where main kept the backticks).
    (re.compile(r"`(.+?)`"), "MONOSPACE"),
    (re.compile(r"\*\*(.+?)\*\*", re.DOTALL), "BOLD"),
    (re.compile(r"__(.+?)__", re.DOTALL), "BOLD"),
    (re.compile(r"~~(.+?)~~", re.DOTALL), "STRIKETHROUGH"),
    (re.compile(r"(?<!\*)\*(?!\*| )(.+?)(?<!\*)\*(?!\*)"), "ITALIC"),
    (re.compile(r"(?<!\w)_(?!_)(.+?)(?<!_)_(?!\w)"), "ITALIC")]

_URL_RE = re.compile(r"https?://[^\s*<>)\]]+")


def _utf16_len(s: str) -> int:
    """Length of *s* in UTF-16 code units."""
    return len(s.encode("utf-16-le")) // 2


def _normalize_bullet_markers(source: str) -> str:
    """Replace Markdown bullet markers with plain Unicode bullets (Signal renders ``- item`` literally).
    Fenced code blocks are kept byte-for-byte: list-looking lines inside code are code, not bullets."""
    parts = split_fenced(source)
    return "".join(re.sub(r"(?m)^([ \t]{0,3})[-*+]\s+", r"\1• ", part) if idx % 2 == 0 else part
                   for idx, part in enumerate(parts))


def markdown_to_signal(text: str) -> tuple[str, list[str]]:
    """Convert markdown to plain text + Signal textStyles list. Signal uses ``bodyRanges`` (signal-cli
    ``textStyle`` / ``textStyles`` params) as ``start:length:STYLE`` with positions in UTF-16 code units.
    Supported styles: BOLD, ITALIC, STRIKETHROUGH, MONOSPACE."""
    # A fenced table becomes one MONOSPACE range in the code-block pass, which shifts every later range.
    text = fence_markdown_tables(_normalize_bullet_markers(re.sub(r"\n{3,}", "\n\n", text).strip()), _TABLE_WIDTH)
    styles: list[tuple[int, int, str]] = []
    code_blocks: list[tuple[int, int]] = []
    # One pass over the original text: code a longer fence kept may hold ``` runs, never re-parsed.
    unwrapped, last = "", 0
    for match in _CODE_BLOCK_RE.finditer(text):
        inner = match.group(2).rstrip("\n")
        unwrapped += text[last : match.start()]
        styles.append((len(unwrapped), len(inner), "MONOSPACE"))
        code_blocks.append((len(unwrapped), len(unwrapped) + len(inner)))
        unwrapped += inner
        last = match.end()
    text = unwrapped + text[last:]
    new_text, last_end = "", 0
    heading_removals: list[tuple[int, int]] = []
    heading_styles: list[tuple[int, int, str]] = []
    for match in _HEADING_RE.finditer(text):
        ms, me = match.start(), match.end()
        if any(cs <= ms < ce for cs, ce in code_blocks):
            continue
        new_text += text[last_end:ms]
        eol = text.find("\n", me)
        if eol == -1:
            eol = len(text)
        heading_text = text[me:eol]
        heading_styles.append((len(new_text), len(heading_text), "BOLD"))
        new_text += heading_text
        heading_removals.append((ms, me - ms))
        last_end = eol
    if heading_removals:
        text = new_text + text[last_end:]
        def _adjust_heading(pos: int) -> int:
            shift = 0
            for r_pos, r_len in heading_removals:
                if r_pos >= pos:
                    break
                shift += min(r_len, pos - r_pos)
            return pos - shift

        code_blocks = [(_adjust_heading(s), _adjust_heading(e)) for s, e in code_blocks]
        adjusted_monospace = [(_adjust_heading(s), _adjust_heading(s + l) - _adjust_heading(s), st)
                              for s, l, st in styles if st == "MONOSPACE"]
        styles = adjusted_monospace + heading_styles
    else:
        styles.extend(heading_styles)
    # Inline markers: seed occupied with code blocks so code text is never restyled. Each pattern
    # scans the gaps between code blocks separately: a marker inside code must not open a match
    # that swallows (and so drops) a real pair in the prose after it.
    all_matches: list[tuple[int, int, int, int, str]] = []
    occupied: list[tuple[int, int]] = list(code_blocks)
    bounds = [0, *(b for block in sorted(code_blocks) for b in block), len(text)]
    gaps = [(bounds[i], bounds[i + 1]) for i in range(0, len(bounds), 2) if bounds[i] < bounds[i + 1]]
    urls = [match.span() for match in _URL_RE.finditer(text)]  # a marker inside an address is part of it
    for pattern, style in _INLINE_PATTERNS:
        for match in (m for gs, ge in gaps for m in pattern.finditer(text, gs, ge)):
            ms, me = match.start(), match.end()
            if not any(ms < oe and me > os for os, oe in occupied) and not any(us < ms < ue for us, ue in urls):
                all_matches.append((ms, me, match.start(1), match.end(1), style))
                occupied.append((ms, me))
    all_matches.sort()
    # Strip the markers, recording (pos, len) removals so earlier block/heading ranges can be
    # shifted, and capturing inline ranges in the stripped text.
    result, last_end = "", 0
    removals: list[tuple[int, int]] = []
    inline_styles: list[tuple[int, int, str]] = []
    for ms, me, g1s, g1e, style in all_matches:
        if g1s > ms:
            removals.append((ms, g1s - ms))
        if me > g1e:
            removals.append((g1e, me - g1e))
        result += text[last_end:ms]
        inner = text[g1s:g1e]
        inline_styles.append((len(result), len(inner), style))
        result += inner
        last_end = me
    removals.sort()

    def _adjust(pos: int) -> int:
        shift = 0
        for remove_pos, remove_len in removals:
            if remove_pos >= pos:
                break
            shift += min(remove_len, pos - remove_pos)
        return pos - shift

    adjusted_prior = [(_adjust(start), _adjust(start + length) - _adjust(start), style)
                      for start, length, style in styles if _adjust(start + length) > _adjust(start)]
    text = result + text[last_end:]
    style_strings: list[str] = []
    for cp_start, cp_len, style_type in sorted(adjusted_prior + inline_styles):
        if 0 <= cp_start and cp_start + cp_len <= len(text):
            u16_start, u16_len = _utf16_len(text[:cp_start]), _utf16_len(text[cp_start : cp_start + cp_len])
            style_strings.append(f"{u16_start}:{u16_len}:{style_type}")
    return text, style_strings
