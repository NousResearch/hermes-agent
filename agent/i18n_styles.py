"""Which parts of a rendered reply are bold, italic or code, for a client that draws formatting itself.

Catalog templates carry chat Markdown (``**Title:** {title}``). Once a value is filled in, nobody can tell
the template's marks from the user's own ``**`` in a chat title. So the marks are read off the template
before it is filled in: under :func:`capture_styles`, ``t()`` swaps them for private tokens, and the reply
then splits into the text as always (:meth:`Styles.plain`) and its styled runs (:meth:`Styles.segments`).
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# A link has no mark: only code sets one, for an address of Hermes' own.
_MARKS = {"code": "`", "strong": "**", "em": "_", "link": ""}
# Code first: its tokens hold no mark, so ``_(see `/context`)_`` still reads as one italic run.
_PATTERNS = (
    ("code", re.compile(r"`([^`\n]+)`")),
    ("strong", re.compile(r"\*\*(.+?)\*\*")),
    ("em", re.compile(r"(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)")),
)


class Styles:
    """The tokens of one capture. Random per capture, so no text a person wrote can hold one."""

    def __init__(self) -> None:
        self._key = secrets.token_hex(8)
        self._token = re.compile(f"\x02{self._key}(/?)(code|strong|em|link)\x03")
        self.active = True

    def wrap(self, text: str, style: str) -> str:
        return f"\x02{self._key}{style}\x03{text}\x02{self._key}/{style}\x03"

    def template(self, text: str) -> str:
        for style, pattern in _PATTERNS:
            text = pattern.sub(lambda match, style=style: self.wrap(match[1], style), text)
        return text

    def plain(self, text: str) -> str:
        """*text* with its marks as the catalog writes them."""
        return self._token.sub(lambda match: _MARKS[match[2]], text)

    def segments(self, text: str) -> list[dict[str, str]]:
        """*text* without marks, as consecutive runs; the innermost style names a nested run."""
        out: list[dict[str, str]] = []
        open_styles: list[str] = []
        at = 0
        for match in self._token.finditer(text):
            _add_run(out, text[at:match.start()], open_styles)
            if match[1]:
                open_styles.pop()
            else:
                open_styles.append(match[2])
            at = match.end()
        _add_run(out, text[at:], open_styles)
        return out


def _add_run(out: list[dict[str, str]], text: str, open_styles: list[str]) -> None:
    if text:
        out.append({"text": text, "style": open_styles[-1]} if open_styles else {"text": text})


_CAPTURE: ContextVar[Styles | None] = ContextVar("i18n_styles", default=None)


@contextmanager
def capture_styles() -> Iterator[Styles]:
    styles = Styles()
    reset = _CAPTURE.set(styles)
    try:
        yield styles
    finally:
        styles.active = False  # a background task started meanwhile copied this context and outlives it
        _CAPTURE.reset(reset)


def _current() -> Styles | None:
    styles = _CAPTURE.get()
    return styles if styles is not None and styles.active else None


def mark_template(text: str) -> str:
    styles = _current()
    return styles.template(text) if styles else text


def styled(text: str, style: str) -> str:
    """A value that code, not a catalog template, sets in bold, italics or code, or as a link."""
    styles = _current()
    return styles.wrap(text, style) if styles else f"{_MARKS[style]}{text}{_MARKS[style]}"
