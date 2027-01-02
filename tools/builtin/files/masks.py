"""Masks in the text a patch looks for, and in the text it returns.

File reads and command output show a mask where the redactor hid a value. An agent that copies such a
line sends the mask as part of the text to find. The precise matching strategies cannot place it, but a
similarity match accepts the real line and the replacement then writes the mask over the hidden value.

The lines a patch quotes back (hints, match lists, diffs) are hidden the way read_file hides them, before any
line number or diff marker goes in front: a marker there would defeat a rule anchored at the line start.
"""

import difflib
import logging
import re
import shlex
from collections import Counter
from functools import partial
from itertools import groupby, zip_longest
from typing import Callable, Iterable, NamedTuple, Optional

from utils.line_diff import diff_text, unified_diff

logger = logging.getLogger(__name__)

HIDDEN_VALUE_PREFIX = "The text to find contains "

# What agent/redact*.py emit: ``***``, ``«redacted:…»`` / ``«redacted-secret»``, ``[REDACTED PRIVATE KEY]``
# and ``9f8e7d...b1a0``. Ordinary text has these shapes too (``main...feature``, ``***Important***``), so a
# match only says that the file's masked view is worth computing.
_MASK_RE = re.compile(r"""\*{3,}|«redacted[^»\n]*»|\[REDACTED[^\]\n]*\]|[^\s"'`]{4,6}\.{3}[^\s"'`]{4}""")
_KEY_MASK = "[REDACTED PRIVATE KEY]"
_VALUE_MASK = "«redacted:"
_KEY_END_RE = re.compile(r"-----END[A-Z ]*PRIVATE KEY")
# Only a file holding one of these is hidden whole: lines from the middle of a key block show no marker.
_KEY_CUES = ("PRIVATE KEY", "Private-Lines:")
_ALL_HIDDEN = "***"
_HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_ROW_ENDS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def _masks(text: str) -> "Counter[str]":
    # A longer run of stars is a banner, or a mask that touches another star: one mark either way.
    return Counter("***" if mask.startswith("***") else mask for mask in _MASK_RE.findall(text))


def _plain(line: str) -> str:
    return "".join(line.split()).casefold()


class _HiddenLine(NamedTuple):
    first: int  # raw lines first..last are shown as the one line ``shown``
    last: int
    shown: str
    raw: str
    masks: "Counter[str]"


def _hidden_lines(content: str, view: str) -> list[_HiddenLine]:
    """The lines of ``view`` that hold a mask the same place of ``content`` does not."""
    raw, shown = content.split("\n"), view.split("\n")
    hidden, i = [], 0
    for j, line in enumerate(shown):
        if i < len(raw) and raw[i] == line:
            i += 1
            continue
        end = i + 1
        if len(raw) != len(shown):  # one line can stand for several
            if _KEY_MASK in line:
                end = _key_block_end(raw, i, shown[j + 1:j + 3])
            elif _VALUE_MASK in line:  # a configured secret, which can hold line breaks
                end = _next_place(raw, i, shown[j + 1:j + 3]) or end
        actual = "\n".join(raw[i:end])
        if masks := _masks(line) - _masks(actual):
            hidden.append(_HiddenLine(i, end - 1, line, actual, masks))
        i = end
    if i != len(raw):
        raise ValueError("the masked view does not line up with the file")
    return hidden


def _key_block_end(raw: list[str], start: int, following: list[str]) -> int:
    """Where the private key at ``start`` ends: at its END line, else where the lines shown after it begin."""
    if start < len(raw) and "-----BEGIN" in raw[start]:
        for k in range(start, len(raw)):
            if _KEY_END_RE.search(raw[k]):
                return k + 1
    return _next_place(raw, start, following) or len(raw) + 1


def _next_place(raw: list[str], start: int, following: list[str]) -> Optional[int]:
    return next((k for k in range(start + 1, len(raw) + 1) if raw[k:k + 2] == following), None)


def _find_hidden(lines: list[str], content: str, view: str, spans: Optional[list[tuple[int, int]]]) -> Optional[str]:
    hidden = _hidden_lines(content, view)
    if spans is None:
        # The agent can copy part of a line, or retype it with other spacing or capitals, so a line of its text
        # only has to read like a part of the shown one.
        places = [(_plain(at.shown), _plain(at.raw), at.masks) for at in hidden]
        return next((mask for line in lines if (masks := _masks(line)) for shown, raw, hides in places
                     if _plain(line) in shown and _plain(line) not in raw for mask in masks if mask in hides), None)
    for start, end in spans:
        first = content.count("\n", 0, start)
        region = content[start:end].split("\n")
        here = [at.masks for at in hidden if at.first < first + len(region) and at.last >= first]
        for shown, actual in zip_longest(lines, region, fillvalue=""):
            for mask in _masks(shown) - _masks(actual):
                if any(mask in masks for masks in here):
                    return mask
    return None


def _redactor():
    from agent import redact  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    return redact


def hidden_value_error(search: str, content: str, path: str = "", *,
                       spans: Optional[list[tuple[int, int]]] = None) -> Optional[str]:
    """Error text when a mask in ``search`` stands for a value hidden in ``content``, else None. It does where
    read_file or ``cat`` shows the mask for ``path`` and the same line of the text does not hold it.
    ``spans``: the parts of ``content`` matched line for line; only their lines count."""
    lines = [line.strip() for line in search.split("\n")]
    if not any(_MASK_RE.search(line) and (spans or line not in content) for line in lines):
        return None
    try:
        redact = _redactor()
        views = (lambda: _file_view(path)(content),
                 lambda: redact.redact_terminal_output(content, f"cat {shlex.quote(path)}"))
        hidden = next((mask for show in views if (mask := _find_hidden(lines, content, show(), spans))), None)
    except Exception:  # nobody can tell what the mask stands for: refusing loses nothing, a false success does
        logger.exception("patch: could not compare the masked view with the file")
        hidden = next(iter(_masks(search)))
    if hidden is None:
        return None
    return (f"{HIDDEN_VALUE_PREFIX}{hidden}, a mask shown in place of a hidden value; the file does not "
            "hold that text there. Nothing was changed. Patch a smaller part that leaves the hidden value out.")


def _file_view(path: str) -> Callable[[str], str]:
    """What read_file does to the text of ``path``."""
    redact = _redactor()
    return partial(redact.redact_sensitive_text, file_read=True, secret_file=redact._is_secret_file_arg(path))


def _in_place(lines: list[str], hide: Callable[[str], str]) -> list[str]:
    """``lines`` hidden together, one shown line for each: a block the view folds into one line shows that
    line in every place it covers, so line numbers and diff hunks stay true."""
    text = "\n".join(lines)
    view = hide(text)
    if view == text:
        return lines
    shown = view.split("\n")
    if len(shown) == len(lines):
        return shown
    # ``_hidden_lines`` gives up on folds it cannot place, which is right for refusing an edit but would
    # blank every diff of such a file. Unchanged lines anchor this alignment instead.
    # Only the part between the same head and tail is aligned: that costs the square of the repeated lines.
    head = _same_start(lines, shown)
    tail = _same_start(lines[head:][::-1], shown[head:][::-1])
    lines, whole = lines[head:len(lines) - tail], lines
    shown = shown[head:len(shown) - tail]
    placed = list(lines)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, lines, shown).get_opcodes():
        if tag != "equal" and i2 - i1 == j2 - j1:
            placed[i1:i2] = shown[j1:j2]
        elif tag != "equal":
            placed[i1:i2] = [shown[j1] if j2 - j1 == 1 else _ALL_HIDDEN] * (i2 - i1)
    return whole[:head] + placed + whole[len(whole) - tail:]


def _same_start(a: list[str], b: list[str]) -> int:
    return next((i for i, (left, right) in enumerate(zip(a, b)) if left != right), min(len(a), len(b)))


class ShownLines:
    """The lines of one file as a patch may quote them. Only the runs asked for are hidden, unless the file
    holds a private key block. Raises when hiding fails: the caller then shows nothing."""

    def __init__(self, lines: list[str], path: str, content: str, *, ends: bool = False):
        """``ends``: each line still carries its line end, which is left out of what is shown."""
        self._lines, self._hide, self._ends = lines, _file_view(path), ends
        self._whole = _in_place(self._raw(0, len(lines)), self._hide) if any(
            cue in content for cue in _KEY_CUES) else None

    def _raw(self, start: int, end: int) -> list[str]:
        return [_split_end(row)[0] for row in self._lines[start:end]] if self._ends else self._lines[start:end]

    def run(self, start: int, end: int) -> list[str]:
        """Lines ``start`` to ``end`` (exclusive)."""
        return self._whole[start:end] if self._whole is not None else _in_place(self._raw(start, end), self._hide)

    def some(self, numbers: Iterable[int]) -> dict[int, str]:
        """The lines at ``numbers``, neighbours hidden together."""
        shown: dict[int, str] = {}
        for _, group in groupby(enumerate(sorted(set(numbers))), key=lambda pair: pair[1] - pair[0]):
            run = [number for _, number in group]
            shown.update(zip(run, self.run(run[0], run[-1] + 1), strict=True))
        return shown


def _split_end(row: str) -> tuple[str, str]:
    at = len(row) - (2 if row.endswith("\r\n") else int(bool(row) and row[-1] in _ROW_ENDS))
    return row[:at], row[at:]


def _hunk_start(start: str, count: Optional[str]) -> int:
    return int(start) - (0 if count == "0" else 1)  # an empty side names the line before it


def _hide_rows(rows: list[str], old: list[str], new: list[str], path: str) -> list[str]:
    """``rows`` of a unified diff with the text behind each marker hidden."""
    sides = {side: ShownLines(lines, path, "".join(lines), ends=True) for side, lines in (("-", old), ("+", new))}
    out, starts = rows[:2], {"-": 0, "+": 0}
    for is_header, group in groupby(rows[2:], key=lambda row: row.startswith("@@")):
        group = list(group)
        if is_header:
            old_at, old_count, new_at, new_count = _HUNK_RE.findall(group[-1])[0]
            starts = {"-": _hunk_start(old_at, old_count), "+": _hunk_start(new_at, new_count)}
            out += group
            continue
        views = {}
        for side, other in (("-", "+"), ("+", "-")):
            size = sum(row[0] != other for row in group)
            views[side] = iter(sides[side].run(starts[side], starts[side] + size))
        for row in group:
            body, end = _split_end(row[1:])
            seen = [next(views[side]) for side, other in (("-", "+"), ("+", "-")) if row[0] != other]
            out.append(row[0] + next((line for line in seen if line != body), body) + end)
    return out


def shown_diff(old: list[str], new: list[str], fromfile: str, tofile: str, path: str) -> str:
    """The unified diff of two files' lines (with their ends), its secrets hidden. The real lines are compared,
    so a changed secret still shows as a change. When hiding fails every line is hidden: the edit has landed,
    and an empty diff would have the display build its own from the raw files."""
    rows = unified_diff(old, new, fromfile, tofile)
    if not rows:
        return ""
    try:
        return diff_text(_hide_rows(rows, old, new, path))
    except Exception:
        logger.exception("patch: could not hide secrets in the diff")
        return diff_text(row if i < 2 or row.startswith("@@") else row[0] + _ALL_HIDDEN + _split_end(row)[1]
                         for i, row in enumerate(rows))


def shown_new_lines(lines: list[str], path: str) -> list[str]:
    """The lines of a file a patch created, as its diff may show them."""
    try:
        return ShownLines(lines, path, "\n".join(lines)).run(0, len(lines))
    except Exception:
        logger.exception("patch: could not hide secrets in the diff")
        return [_ALL_HIDDEN] * len(lines)
