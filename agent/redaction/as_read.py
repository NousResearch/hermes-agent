"""Hide the secrets a person would read in text that holds control codes.

A colour, a cursor move, a link or an invisible character inside a key, or inside the name in front of it, keeps
every pattern from matching, while a terminal, a chat or a later strip shows the key whole. ``as_read`` runs a
hiding function once more on such lines as they read without the codes, and takes a line from that result only
when something in it had to be hidden. All other text keeps its codes.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import wraps
from os.path import commonprefix
from typing import ParamSpec

from agent.redaction.lazy_pattern import lazy_compile
from utils.text import strip_ansi

P = ParamSpec("P")

# Characters that show nothing (Unicode Default_Ignorable_Code_Point) plus control characters but tab and line ends.
_INVISIBLE = (
    "\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f"
    "\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U000e0000-\U000e0fff")
_ASCII_CONTROLS = [c for c in map(chr, range(128)) if not c.isprintable() and c not in "\t\n\r"]
_INVISIBLE_RE = lazy_compile(f"[{_INVISIBLE}]")
_NOISE_RE = lazy_compile(f"[{_INVISIBLE}]|\r(?!\n|\\Z)")
# What moves the cursor inside a line, so that later text overwrites or joins earlier text.
_MOVES_RE = lazy_compile("[\b\r]|(?:\x1b\\[|\x9b)[0-9;]*[CDGKPX`a]")
_CURSOR_RE = lazy_compile("(?:\x1b\\[|\x9b)[0-9;]*[CDGPX`a]")
_STEP_RE = lazy_compile("(?:\x1b\\[|\x9b)([0-9]*)[0-9;]*([CDGKPX`a])|([\b\r])|([^\x1b\x9b\b\r]+)|.", re.DOTALL)
_OSC_RE = lazy_compile("(?:\x1b\\]|\x9d)[\\s\\S]*?(?:\x07|\x1b\\\\|\x9c)")
_STRING_RE = lazy_compile("\x1b[PX^_][\\s\\S]*?\x1b\\\\")
_ESCAPE_RE = lazy_compile("(?:\x1b\\[|\x9b)[0-?]*[ -/]*[@-~]|\x1b(?:[ -/]+[0-~]|[0-~])")
_KEY_BLOCK_CUES = ("PRIVATE KEY", "Private-Lines:")
_ALWAYS_WHOLE_CHARS = 20_000  # shorter text is not worth the cheap look at single lines
_MAX_COLUMN = 1_000  # a cursor move right of the text goes no further than this


def as_read(hide: Callable[P, str]) -> Callable[P, str]:
    """Make ``hide(text, ...)`` also hide what only shows once the control codes in *text* are gone."""
    @wraps(hide)
    def hide_as_read(*args: P.args, **kwargs: P.kwargs) -> str:
        out, text = hide(*args, **kwargs), args[0]
        if not isinstance(text, str) or not _has_noise(text):
            return out

        def again(part: str) -> str:
            return hide(*(part, *args[1:]), **kwargs)  # ty: ignore[invalid-argument-type] -- the text is the first argument

        before, after = text.split("\n"), out.split("\n")
        if len(before) != len(after):  # a key block became one line: only the whole text can be compared
            seen = again("\n".join(map(_strip, before)))
            if seen != "\n".join(map(_strip, after)):
                after = seen.split("\n")
            before = after
        for noise, read in ((_NOISE_RE, _strip), (_MOVES_RE, _render)):
            after = _hide_reading(before, after, noise, read, again)
            before = before if len(before) == len(after) else after
        return "\n".join(after)

    return hide_as_read


def _has_noise(text: str) -> bool:
    if not text.isascii():
        return _NOISE_RE.search(text) is not None
    # One fast scan per character beats a character class by far.
    return any(c in text for c in _ASCII_CONTROLS) or ("\r" in text and _NOISE_RE.search(text) is not None)


def strip_codes(text: str, hide: Callable[[str], str]) -> str:
    """``strip_ansi`` for text that is hidden afterwards. Text with cursor moves is hidden once before too: without
    them nobody can tell which characters were typed over."""
    return strip_ansi(hide(text) if _CURSOR_RE.search(text) else text)


def _hide_reading(before: list[str], after: list[str], noise: re.Pattern[str], read: Callable[[str], str],
                  hide: Callable[[str], str]) -> list[str]:
    """*after*, the lines of *before* with their secrets hidden, without those only *read* shows."""
    noisy = [i for i, line in enumerate(before) if noise.search(line.removesuffix("\r"))]
    if not noisy:
        return after
    plain, masked = list(before), list(after)
    for i in noisy:
        plain[i] = read(before[i])
        masked[i] = plain[i] if after[i] == before[i] else read(after[i])
    same = masked == plain
    if _nothing_near(plain, noisy, hide) and (same or _nothing_near(masked, noisy, hide)):
        return after
    seen = hide("\n".join(plain)).split("\n")
    if same and seen == plain:
        return after
    hidden = seen if same else hide("\n".join(masked)).split("\n")
    for start, end in ((plain, seen), (masked, hidden)):
        if len(end) != len(after):  # a key block became one line
            return _swap_middle(after, start, end)
    result = list(after)
    for i, line in enumerate(masked):
        # Hiding made the line shorter: its cursor moves would now join other characters than before.
        shifted = after[i] != before[i] and _CURSOR_RE.search(after[i]) is not None
        if seen[i] == plain[i] or (seen[i] == line and not shifted):
            continue  # nothing to hide, or already hidden: the line keeps its codes
        if (joined := _join_readings(line, seen[i], hidden[i], plain[i])) != line or shifted:
            result[i] = joined
    return result


def _nothing_near(lines: list[str], noisy: list[int], hide: Callable[[str], str]) -> bool:
    """A cheap look: does *hide* leave the *noisy* lines and their neighbours as they are?"""
    if sum(map(len, lines)) < _ALWAYS_WHOLE_CHARS or any(cue in lines[i] for i in noisy for cue in _KEY_BLOCK_CUES):
        return False  # the lines of a key block, or of an unclosed quote, depend on each other
    near, last = [], -1
    around = {k for i in noisy for k in (i - 1, i, i + 1) if 0 <= k < len(lines)}
    for i in sorted(around):
        near += ["", ""] if i != last + 1 else []
        near.append(lines[i])
        last = i
    text = "\n".join(near)
    return hide(text) == text


def _join_readings(line: str, seen: str, hidden: str, plain: str) -> str:
    """One line from three: *line* as hidden with its codes, *seen* as hidden after they were removed from *plain*,
    and *hidden*, both one after the other. The codes can also have shown a secret that *seen* does not hide."""
    head = len(commonprefix((seen, hidden)))
    tail = len(commonprefix((seen[head:][::-1], hidden[head:][::-1])))
    if f"{seen[:head]}***{seen[len(seen) - tail:]}" == line:
        return line
    if not set(seen.split()) & set(plain.split()) - set(line.split()):
        return seen
    shown = seen[:head]
    return shown[:len(shown) - len(shown.split(" ")[-1])] + "***"


def _swap_middle(lines: list[str], read: list[str], hidden: list[str]) -> list[str]:
    """*lines* with the part that changed between *read* and *hidden* taken from *hidden*."""
    head = len(commonprefix((read, hidden)))
    tail = len(commonprefix((read[head:][::-1], hidden[head:][::-1])))
    return lines[:head] + hidden[head:len(hidden) - tail] + lines[len(lines) - tail:]


def _strip(line: str) -> str:
    # Each pass ends at the last terminator, so an opening without an end cannot scan the line again and again.
    end = max(line.rfind("\x07"), line.rfind("\x1b\\") + 1, line.rfind("\x9c")) + 1
    line = _OSC_RE.sub("", line[:end]) + line[end:]
    end = line.rfind("\x1b\\") + 2 if "\x1b\\" in line else 0
    line = _STRING_RE.sub("", line[:end]) + line[end:]
    return _INVISIBLE_RE.sub("", _ESCAPE_RE.sub("", line))


def _render(line: str) -> str:
    """The line as a terminal shows it after its cursor moves."""
    cells: list[str] = []
    at, work = 0, 20 * len(line) + 100_000
    for step in _STEP_RE.finditer(_keep_moves(line)):
        count, move, control, text = step.groups()
        n = min(int(count[:6]), _MAX_COLUMN) if count else 1
        if text:
            cells += [" "] * (at - len(cells))
            cells[at:at + len(text)] = text
            at += len(text)
        elif control:
            at = 0 if control == "\r" else max(0, at - 1)
        elif move in ("C", "a"):
            at = max(at, min(at + n, max(len(cells), _MAX_COLUMN)))
        elif move == "D":
            at = max(0, at - n)
        elif move in ("G", "`"):
            at = max(0, n - 1)
        elif work < 0:
            return _strip(line)  # built to be slow, not to be read
        elif move == "P":
            work -= len(cells) - at
            del cells[at:at + n]
        elif move == "X":
            cells[at:at + n] = " " * min(n, max(0, len(cells) - at))
        elif move == "K":
            if count in ("", "0"):
                del cells[at:]
            else:
                end = len(cells) if count == "2" else min(at + 1, len(cells))
                work -= end
                cells[:end] = " " * end
    return "".join(cells)


def _keep_moves(line: str) -> str:
    """*line* with only its text and its cursor moves."""
    kept, last = [], 0
    for move in _MOVES_RE.finditer(line):
        kept += [_strip(line[last:move.start()]), move[0]]
        last = move.end()
    return "".join([*kept, _strip(line[last:])])
