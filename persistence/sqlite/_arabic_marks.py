"""Arabic harakat are ignored by search; stored messages keep them.

The marks (Unicode category Mn) are token separators to ``unicode61``, so «مرجّح» would index as «مرج» «ح»,
while Arabic is normally typed without them. Persian and Urdu write the same marks. The indexes hold mark-free
text and the scans that read stored text drop the marks too (:func:`mark_free_sql`); a query drops its own to match.
"""
import re

ARABIC_MARKS = "".join(map(chr, range(0x064B, 0x0653))) + "\u0670"  # fathatan..sukun, superscript alef
_WITHOUT_MARKS = str.maketrans("", "", ARABIC_MARKS)
# Letters of the Arabic script; a term holding one can carry marks. The marks themselves are excluded.
_LETTER_RE = re.compile("[\u0621-\u064a\u066e\u066f\u0671-\u06d3\u06d5\u06fa-\u06ff\u0750-\u077f]")

# Marks inside a word. One standing alone is left to the tokenizer, so dropping the rest never empties an operand.
_ATTACHED_MARKS_RE = re.compile(f"(?<=[^\\s\"()*{ARABIC_MARKS}])[{ARABIC_MARKS}]+")


def has_arabic(text: str) -> bool:
    return _LETTER_RE.search(text) is not None


def has_marks(text: str) -> bool:
    return text != strip_marks(text)


def strip_marks(text: str) -> str:
    return text.translate(_WITHOUT_MARKS)


def strip_attached_marks(query: str) -> str:
    """A MATCH expression for a mark-free index: the marks inside its words dropped."""
    return _ATTACHED_MARKS_RE.sub("", query)


def mark_free_sql(expression: str) -> str:
    """*expression* without the marks, in plain SQL: every writer's triggers can run it, with no user function."""
    for mark in ARABIC_MARKS:
        expression = f"replace({expression}, char({ord(mark)}), '')"
    return expression

