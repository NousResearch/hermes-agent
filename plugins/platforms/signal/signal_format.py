"""Shared Signal formatting helpers: Markdown → Signal native formatting lives here so both the live
adapter and the standalone send paths emit the same bodyRanges."""

from __future__ import annotations

import re

from agent.markdown_tables import is_table_divider, realign_markdown_tables

# Signal has no fixed-width client area; this budgets for a phone screen in the app's
# monospace face. Tables wider than this fall back to realign_markdown_tables()'s
# vertical Key: value rendering rather than soft-wrapping mid-cell.
_TABLE_WIDTH = 40

# Any fence length (CommonMark): code_fence() wraps a command that contains ``` in a longer run,
# and a ``` inside it must not close the block.
_CODE_BLOCK_RE = re.compile(r"(`{3,})[a-zA-Z0-9_+-]*\n?(.*?)\1(?!`)", re.DOTALL)
_FENCE_SPLIT_RE = re.compile(r"((`{3,}).*?\2(?!`))", re.DOTALL)


def _split_fenced(source: str) -> list[str]:
    """``[prose, fenced, prose, ...]``: the fence pattern has a nested backreference group."""
    parts, last = [], 0
    for match in _FENCE_SPLIT_RE.finditer(source):
        parts += [source[last:match.start()], match.group(1)]
        last = match.end()
    return parts + [source[last:]]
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


def _utf16_len(s: str) -> int:
    """Length of *s* in UTF-16 code units."""
    return len(s.encode("utf-16-le")) // 2


def _normalize_bullet_markers(source: str) -> str:
    """Replace Markdown bullet markers with plain Unicode bullets (Signal renders ``- item`` literally).
    Fenced code blocks are kept byte-for-byte: list-looking lines inside code are code, not bullets."""
    parts = _split_fenced(source)
    return "".join(re.sub(r"(?m)^([ \t]{0,3})[-*+]\s+", r"\1• ", part) if idx % 2 == 0 else part
                   for idx, part in enumerate(parts))


def _fence_tables(source: str) -> str:
    """Re-align every GFM table outside a code fence and wrap it in a fence, so the code-block pass
    in markdown_to_signal() records one MONOSPACE range over the aligned block and shifts every
    later range for it. Fenced regions are left alone: a pipe table inside a code block is code."""
    parts = _split_fenced(source)
    return "".join(part if idx % 2 else _fence_unfenced_tables(part) for idx, part in enumerate(parts))


def _fence_unfenced_tables(text: str) -> str:
    if "|" not in text:
        return text
    lines, out = text.split("\n"), []
    i, n = 0, len(lines)
    while i < n:
        # Same block rule as realign_markdown_tables(): header row, divider, contiguous pipe rows.
        if "|" in lines[i] and i + 1 < n and is_table_divider(lines[i + 1]):
            j = i + 2
            while j < n and "|" in lines[j] and lines[j].strip():
                j += 1
            out += ["```", realign_markdown_tables("\n".join(lines[i:j]), _TABLE_WIDTH, line_breaks=True), "```"]
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def markdown_to_signal(text: str) -> tuple[str, list[str]]:
    """Convert markdown to plain text + Signal textStyles list. Signal uses ``bodyRanges`` (signal-cli
    ``textStyle`` / ``textStyles`` params) as ``start:length:STYLE`` with positions in UTF-16 code units.
    Supported styles: BOLD, ITALIC, STRIKETHROUGH, MONOSPACE."""
    text = _fence_tables(_normalize_bullet_markers(re.sub(r"\n{3,}", "\n\n", text).strip()))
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
    for pattern, style in _INLINE_PATTERNS:
        for match in (m for gs, ge in gaps for m in pattern.finditer(text, gs, ge)):
            ms, me = match.start(), match.end()
            if not any(ms < oe and me > os for os, oe in occupied):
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


_STYLE_MARKERS = {"BOLD": "**", "ITALIC": "*", "STRIKETHROUGH": "~~", "SPOILER": "||", "MONOSPACE": "`"}
_MENTION = "\uFFFC"  # Signal's placeholder character for an @mention


def signal_to_markdown(text: str, mentions: list[dict] | None, styles: list[dict] | None) -> str:
    """Incoming body with @mentions named and text styles written as the markdown ``markdown_to_signal``
    reads. Both kinds of range count UTF-16 code units of the original *text*, so they are applied
    together. A slash command keeps its plain text: markers would stop it from being recognized. So does
    a one-line message that is bold, italic or code from end to end: emphasis on everything says nothing,
    and a "yes" or "2" must still answer a prompt. Struck or hidden text always keeps its markers."""
    raw = text.encode("utf-16-le", "surrogatepass")

    def cut(start: int, end: int) -> str:
        return raw[2 * start : 2 * end].decode("utf-16-le", "replace")

    names = {m.get("start", 0): (m.get("start", 0) + m.get("length", 1),
                                 f"@{m.get('number') or m.get('uuid') or 'user'}")
             for m in (mentions or []) if _MENTION in text}
    spans: list[tuple[int, int, str]] = []
    plain = text.replace(_MENTION, "").strip()
    if not plain.startswith("/"):
        for style in styles or []:
            marker, start = _STYLE_MARKERS.get(style.get("style", "")), style.get("start", 0)
            body = cut(start, start + style.get("length", 0))
            words = body.replace(_MENTION, "").strip()
            if marker is None or not words or (words == plain and "\n" not in plain and marker not in ("~~", "||")):
                continue
            start += len(body) - len(body.lstrip())  # "** x **" is not markdown; whitespace is one unit each
            if marker == "`" and ("\n" in body or "`" in body):
                marker = "```"
            spans.append((start, start + _utf16_len(body.strip()), marker))
    if not names and not spans:
        return text
    # Between two cuts the set of open styles is constant. Crossing styles are closed and reopened so
    # the markers always nest, and code stays innermost: markers inside it would read as its text.
    cuts = sorted({0, len(raw) // 2, *(edge for start, end, _ in spans for edge in (start, end)),
                   *(edge for start, (end, _name) in names.items() for edge in (start, end))})
    out: list[str] = []
    open_spans: list[tuple[int, int, str]] = []
    for at, following in zip(cuts, [*cuts[1:], cuts[-1]], strict=True):
        active = [span for span in spans if span[0] <= at < span[1]]
        keep = 0
        while keep < len(open_spans) and open_spans[keep] in active and (
                "`" not in open_spans[keep][2] or len(active) == keep + 1):
            keep += 1
        out += [_marker(span, closing=True) for span in reversed(open_spans[keep:])]
        opening = sorted((span for span in active if span not in open_spans[:keep]),
                         key=lambda span: ("`" in span[2], -span[1]))
        out += [_marker(span) for span in opening]
        open_spans[keep:] = opening
        out.append(names[at][1] if at in names else cut(at, following))
    return "".join(out)


def _marker(span: tuple[int, int, str], *, closing: bool = False) -> str:
    if span[2] != "```":
        return span[2]
    return "\n```" if closing else "```\n"
