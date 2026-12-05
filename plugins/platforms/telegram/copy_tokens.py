"""Wrap machine-readable tokens in inline code so one tap copies them.

Telegram renders ``inline code`` monospace and copies it on tap; bold or plain text does not.
An amount, an invoice number or a date in a chat bubble is almost always about to be re-typed
somewhere else, so the agent's own prose is a poor carrier for it.

The wrap must happen on the agent markdown *before* MarkdownV2 conversion: afterwards every
backtick outside a code region is escaped to ``\\``` and the reply would show raw markup.
Applying it to the rich-message markdown is safe too, code spans render natively there.

Only ASCII tokens are wrapped. Persian-Indic digits (۰-۹) stay in prose: pasting them into a
spreadsheet or ERPNext field does not transliterate, and Persian text inside monospace loses
RTL shaping in several clients.
"""

from __future__ import annotations

import bisect
import os
import re

from plugins.platforms.telegram.rich_code_regions import map_outside_code

# Agent markdown is machine-facing, not a template language: the tokens below are the shapes
# ERPNext/Frappe emit (document names, money, dates) plus the identifiers people paste around.
_LONGEST_FIRST = (
    # ACC-SINV-2026-00529, ACC-PAY-2026-00012, ACC-JV-2026-00001, PE-2026-00001
    r"(?<![\w-])(?:ACC-)?(?:SINV|PINV|PAY|JV|PE|PUR|DN|SR|QTN|SO|PO|SE|MR)-[0-9]{4}-[0-9]+(?![\w-])",
    r"(?<![\w-])(?:[0-9]{4}[ -]){3}[0-9]{4}(?![\w-])",          # 6037 9977 1234 5678
    r"(?<![\w+])\+?[0-9]{10,15}(?![\w])",                     # 989121234567
    r"(?<![\w/])(?:13|14)[0-9]{2}/[0-9]{2}/[0-9]{2}(?![\w/])",      # 1405/09/05 (Jalali)
    r"(?<![\w/])[0-9]{4}-[0-9]{2}-[0-9]{2}(?![\w/])",               # 2026-11-26 (ISO)
    r"(?<![\w.,/$])[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?(?![\w.,/])",  # 2,787,100,000
    r"(?<![\w.,/$])[0-9]{5,}(?![\w.,/])",                      # 2787100000
)
_TOKEN_RE = re.compile("|".join(f"(?:{p})" for p in _LONGEST_FIRST))

# Stretches that must never be rewritten: a URL's digits are part of an address, math is not
# data, and an HTML attribute is markup the rich path parses.
_SKIP_RE = re.compile(
    r"(?:https?://|tg://|mailto:)[^\s<>()]+"     # URLs (trailing punctuation left out below)
    r"|</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>\n]*)?>"   # HTML/Markdown-in-HTML tags
    r"|\$\$?[^$\n]+\$\$?"                        # inline/block math
)

def copy_tokens_enabled() -> bool:
    """``TELEGRAM_COPY_TOKENS=0`` turns the pass off without a code change."""
    return os.environ.get("TELEGRAM_COPY_TOKENS", "1").strip().lower() not in {"0", "false", "no", "off"}


def _wrap_segment(segment: str) -> str:
    """Wrap matchable tokens of one stretch of prose (never code: the caller excludes regions).

    Skipped stretches are tested by position rather than stashed behind a placeholder: a
    placeholder ends the text run it replaced, so ``$1,000-$2,000`` left ``2,000`` looking
    like a bare amount to the lookbehind that had just excluded it.
    """
    skips = [(m.start(), m.end()) for m in _SKIP_RE.finditer(segment)]
    if not skips:
        return _TOKEN_RE.sub(lambda m: f"`{m.group(0)}`", segment)
    starts = [start for start, _ in skips]

    def _wrap(match: re.Match) -> str:
        index = bisect.bisect_right(starts, match.start()) - 1
        if index >= 0 and skips[index][0] <= match.start() < skips[index][1]:
            return match.group(0)
        return f"`{match.group(0)}`"

    return _TOKEN_RE.sub(_wrap, segment)


def monospace_tokens(markdown: str) -> str:
    """*markdown* with data tokens wrapped in inline code; code regions are left untouched."""
    if not markdown or not copy_tokens_enabled():
        return markdown
    return map_outside_code(markdown, _wrap_segment)