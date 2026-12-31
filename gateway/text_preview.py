"""A Markdown reply as one line of plain text, for list rows and notifications.

Separate from ``strip_markdown`` (what messaging platforms send): a preview drops the layout too, and must
also read text whose line breaks are already gone (``collapsed``), where a heading, list or table mark
sits mid-line and the end may be cut inside a mark. When a character could be ordinary text, it stays.
"""
import re

from gateway.platforms.helpers import (
    MD_LINK_LABEL, TABLE_SEPARATOR_RE, split_markdown_table_row, strip_prose_markdown, unescape_md_link_label)

# Enough source for any preview; keeps the cost flat on a very long reply.
_SOURCE_CHARS = 3000
_LONG_TARGET_RE = re.compile(r"\]\((?:https?:|data:)[^()\s]{40,}\)")
# A sign before an amount is content, never a list or quote mark; the \x02 after it hides it from those rules.
_SIGN_RE = re.compile(r"(?<!\S)([-+>])(?!\s+(?:\[[ xX]\]\s|\[[^\[\]]*\]\(|#{1,6}\s|[-*+]\s))(?=\s[\W_]{0,12}(?:[A-Z]{1,3}(?=\$)|(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|INR|CNY|Rs|kr)\W?)?"
                      r"[\d$€£¥₹])")
_TARGET = r"\(<?(?:[a-z][\w+.-]*:|[/#]|\.{1,2}/|[\w-]+[./])"  # an address, not a regex group after a class
_LINK_RE = re.compile(r"(?<![A-Za-z0-9])!?\[(" + MD_LINK_LABEL + r")\]" + _TARGET + r"(?:[^()]|\([^()]*\))*\)")
_URL_RE = re.compile(r"<?(https?://[^\s*<>)\]\x00]+)>?")
# A star or underscore that touches a path, glob, operator or identifier is not emphasis.
_INLINE_RULES = (
    (re.compile(r"(?<![A-Za-z0-9*\\/])\*\*(?=[/.])([^*]*[^\s*/])\*\*(?![\w/*]|\.\w)"), r"\1"),  # a bold path, not a glob
    *((re.compile(r"(?:(?<![A-Za-z0-9*\\\])])|(?<!\*)(?=\*+[^\x00-\x7f]))" + stars + r"(?![\s*/.])(.+?)(?<![\s*])"
                  + stars + r"(?!\*)" + after), r"\1")
      for stars, after in ((r"\*\*\*", ""), (r"\*\*", ""), (r"\*", r"(?![A-Za-z0-9/]|\.\w)"))),
    (re.compile(r"(?<![\w/\\.])__(?![\s_])(?![a-z0-9_]+__)(.+?)(?<![\s_])__(?![\w/])"), r"\1"),
    (re.compile(r"(?<![\w/\\.])_(?![\s_])([^_]+?)(?<!\s)_(?![\w/]|\.\w)"), r"\1"),
    (re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"), r"\1"),
    (re.compile(r"<br\s*/?>", re.IGNORECASE), " "),
)
# A card the chat draws in place (apps/desktop/src/lib/transcript-directives.ts): its attributes are not prose.
_DIRECTIVE_RE = re.compile(r"(?<!\S)::[a-z][a-z0-9-]{0,63}\{[^{}]{0,2048}\}")
_CUT_DIRECTIVE_RE = re.compile(r"(?<!\S)::[a-z][a-z0-9-]{0,63}(?:\{[^{}]*)?$")
_RULE_LINE_RE = re.compile(r"(?:-{3,}|={3,}|\*{3,}|_{3,}|`{3,}\S*|~{3,}\S*)")
_HEADING_RE = re.compile(r"#{1,6}\s+(.*?)(?:\s+#+)?")
_ITEM_RE = re.compile(r"(?:[-*+•]\s+(?:\[[ xX]\]\s+)?|(?=\d{1,3}[.)]\s))")
_NEEDS_STOP_RE = re.compile(r"[A-Za-z0-9)\]\"'%\x00\x01]$")

# Collapsed text: only marks that cannot be ordinary text there start a new line again.
_COLLAPSED_MARKS = (
    (re.compile(r"(?<!\S)(?:-{3,}|\*{3,}|_{3,})(?!\S)"), "\n\n"),
    (re.compile(r"(?<!\S)#{2,6}\s+(?=\S)|(?<=[.!?:]\s)#\s+(?=[^\W\d_])"), "\n## "),
    (re.compile(r"(?<=[:.!?;])\s+[-*+•]\s+(?=\S)|\s[-*+]\s+(?=\[[ xX]\]\s)"), "\n- "),
    (re.compile(r"(?<=[:.!?])\s+>\s+(?=\S)"), "\n> "),
)
_CELL = r"(?:[^|\\]|\\.)*\|"
_COLLAPSED_DIVIDER_RE = re.compile(r"\|(?:\s*(?::-+:?|-+:|-{2,})\s*\|)+")
_CUT_DIVIDER_RE = re.compile(r"\|((?:" + _CELL + r")+)\s*(\|[\s:|-]*)$")


def plain_preview(text: str, *, collapsed: bool = False, cut: bool = False) -> str:
    """*text* as one plain line. ``collapsed``: its line breaks are already spaces. ``cut``: its end was
    cut off, so a mark or link left open there is dropped."""
    text = re.sub("[\x01\x02]", "", str(text or ""))  # used below as placeholders
    if len(text) > _SOURCE_CHARS:
        # Long addresses are not shown; unshortened, they use up the source and the end falls inside one.
        text = _LONG_TARGET_RE.sub("](#)", text)[:_SOURCE_CHARS]
    text = _SIGN_RE.sub("\\1\x02", text)
    plain = strip_prose_markdown(text, lambda prose: _plain_prose(prose, collapsed, cut))
    return " ".join(plain.replace("\x02", "").split())


def _plain_prose(prose: str, collapsed: bool, cut: bool) -> str:
    prose = _DIRECTIVE_RE.sub("", prose)
    if cut:
        prose = _CUT_DIRECTIVE_RE.sub("", prose)
    if collapsed:
        prose = _reflow(prose, cut)
    out = ""
    for block in _blocks(prose.split("\n")):
        piece = _inline(block, cut)
        if piece:
            out += (". " if _NEEDS_STOP_RE.search(out) else " ") + piece if out else piece
    return out


def _blocks(lines: list[str]) -> list[str]:
    """Each heading, list item, table and paragraph as one line without its layout mark."""
    blocks, open_paragraph, i = [], False, 0
    while i < len(lines):
        line = re.sub(r"^(?:>(?:\s+|$))+", "", lines[i].strip())
        if "|" in line and i + 1 < len(lines) and TABLE_SEPARATOR_RE.match(lines[i + 1]):
            end = i + 2
            while end < len(lines) and "|" in lines[end]:
                end += 1
            blocks.append(_table([split_markdown_table_row(row) for row in (line, *lines[i + 2:end])]))
            open_paragraph, i = False, end
            continue
        i += 1
        heading = _HEADING_RE.fullmatch(line)
        item = None if heading else _ITEM_RE.match(line)
        if not line or _RULE_LINE_RE.fullmatch(line):
            open_paragraph = False
        elif heading or item or not open_paragraph:
            blocks.append(heading[1] if heading else line[item.end():] if item else line)
            open_paragraph = not heading
        else:
            blocks[-1] += " " + line
    return blocks


def _table(rows: list[list[str]]) -> str:
    """``shop: Open 12, Failing 1; docs: ...``: each row named by its first cell."""
    header, *body = rows
    said = []
    for label, *cells in body:
        named = [value if len(header) < 3 or not name else f"{name} {value}"
                 for name, value in zip(header[1:], cells) if value]
        said.append(": ".join(part for part in (label, ", ".join(named)) if part))
    return "; ".join(filter(None, said)) or ", ".join(filter(None, header))


def _inline(text: str, cut: bool) -> str:
    urls: list[str] = []

    def keep_url(match: re.Match[str]) -> str:
        urls.append(match[1])
        return f"\x01{len(urls) - 1}\x01"

    text = _LINK_RE.sub(lambda match: unescape_md_link_label(match[1]), text)
    text = _URL_RE.sub(keep_url, text)
    for pattern, replacement in _INLINE_RULES:
        text = pattern.sub(replacement, text)
    if cut:
        # The one bold run whose closing mark was cut off.
        text = re.sub(r"(?<![A-Za-z0-9*/\\])\*\*(?![\s*/.]|kwargs)((?:(?!\*\*).)*)$", r"\1", text)
    return re.sub("\x01(\\d+)\x01", lambda match: urls[int(match[1])], text).strip()


def _reflow(text: str, cut: bool) -> str:
    """Collapsed text with its certain block marks at line starts again, and an open mark at a cut closed."""
    if cut:
        text = text.rstrip()
        text = re.sub(r"(?<![A-Za-z0-9\\])!?\[([^\[\]]*)(?:\](?:\((?:h[tps]{0,4})?|" + _TARGET + r"[^)]*)?)?$", r"\1", text)
        text = re.sub(r"`+([^`]*)$", r"\1", text)
        text = re.sub(r"(?<=\s)(?:#{1,6}|[-+>|]|\*{1,3})$|(?<=\S)\*{1,2}$", _open_star, text)
    text = _reflow_tables(text, cut)
    for pattern, replacement in _COLLAPSED_MARKS:
        text = pattern.sub(replacement, text)
    return text


def _open_star(match: re.Match[str]) -> str:
    """A closing ``**`` that the cut left whole still closes its run; a lone mark is dropped."""
    before = match.string[:match.start()]
    return match[0] if match[0] == "**" and before.count("**") % 2 else ""


def _reflow_tables(text: str, cut: bool) -> str:
    out, first = "", _COLLAPSED_DIVIDER_RE.search(text)
    header = _CUT_DIVIDER_RE.search(text) if cut else None
    if header and (first is None or first.start() >= header.start(2)):
        # Cut inside the divider row: only the column names are left.
        names = ", ".join(filter(None, (cell.strip() for cell in header[1].split("|"))))
        return f"{text[:header.start()]}\n\n{names}"
    while divider := _COLLAPSED_DIVIDER_RE.search(text):
        width = divider[0].count("|") - 1
        before, text = text[:divider.start()].rstrip(), text[divider.end():]
        header = re.search(r"\|(?:" + _CELL + "){" + str(width) + "}$", before)
        if header is None:
            out += before + "\n"
            continue
        out += before[:header.start()] + "\n" + header[0] + "\n" + "|---" * width + "|\n"
        while row := re.match(r"\s*\|(?:" + _CELL + "){" + str(width) + "}", text):
            out, text = out + row[0].strip() + "\n", text[row.end():]
        if cut and text.lstrip().startswith("|"):
            out, text = out + text.strip() + "\n", ""
        out += "\n"
    return out + text
