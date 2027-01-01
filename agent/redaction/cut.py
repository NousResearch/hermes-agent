"""Cut long text without leaving part of a secret at the cut.

The patterns that hide secrets need the whole secret: ``ghp_`` and ten more characters, or the ``KEY=`` before
a value. Text that is cut first and hidden afterwards shows the rest of a secret the cut went through.

``clean_cut`` proves a cut instead of knowing the patterns. Either the kept side and a little beyond it read the
same after hiding both sides together, so hiding found nothing at the cut. Or hiding the two sides apart gives
exactly what hiding them together gives, so no secret spans the cut. Otherwise the cut moves into the kept side until one of them holds.
Hiding everything first and cutting the result is not enough either: it can cut a mask (``hp_Q7...VbNm``).
Where nothing near the cut is hidden the cut stays, so text without a secret is cut as before.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from utils.text import strip_ansi

# Text either side of a cut a caller keeps for the check. A 4096-bit private key is about 3,300 characters.
CONTEXT_CHARS = 8_192
# What the check reads of it when no private key is near, and from there to the ends of the lines.
_NEAR_CHARS = 1_024
# How much further back a line's start, or that of a private key, is looked for. A name even further in front of its
# value is not seen; the value then counts as ordinary text.
LONG_RUN_CHARS = 65_536
# Hiding must have found nothing up to this far beyond the cut: longer than what a mask shows of a secret
# (``ghp_Q7...VbNm``) and than the name in front of one (``Proxy-Authorization: Bearer ``).
_MARGIN_CHARS = 32
_PRIVATE_KEY_CUES = ("PRIVATE KEY", "Private-Lines:")
SPILL_CAP_NOTICE = "\n... [spill capped at 5,000,000 chars] ...\n"  # ends a saved terminal output at its limit
CUT_LINE_MARK = "... [truncated]"  # ends a line that ``read_file`` cut at its length limit
_BREAK_RE = re.compile(r"[\s,;&{}()\[\]<>|]")
_MAX_STEPS = 24

Hide = Callable[[str], str]


def clean_cut(text: str, at: int, hide: Hide, *, keep: str) -> int:
    """Where to cut *text* instead of at *at* so no secret spans the cut. *keep* is the side that is shown:
    ``"head"`` moves the cut back, ``"tail"`` moves it forward. *hide* is what the shown text goes through later."""
    if not 0 < at < len(text):
        return at
    start, end = _window(text, at)
    window = strip_ansi(text[start:end])
    hidden = hide(window)
    if hidden == window or (
            hidden.startswith(strip_ansi(text[start:min(end, at + _MARGIN_CHARS)])) if keep == "head"
            else hidden.endswith(strip_ansi(text[max(start, at - _MARGIN_CHARS):end]))):
        return at
    for cut in _candidates(text, at, start, end, keep):
        if hide(strip_ansi(text[start:cut])) + hide(strip_ansi(text[cut:end])) == hidden:
            return cut
    return start if keep == "head" else end


def hidden_head(text: str, limit: int, hide: Hide) -> str:
    """The first *limit* characters of *text* with its secrets hidden, less when a secret crosses that end."""
    return hide(text[:clean_cut(text, limit, hide, keep="head")])


def hidden_strings(value: Any, limit: int, hide: Hide) -> Any:
    """*value* with the secrets in its strings hidden, for a value of which *limit* characters are shown as JSON or
    ``repr``. Those write a line break as ``\\n``, and with that ``n`` in front of it a token is not recognised."""
    if isinstance(value, str):
        return hidden_head(value, limit, hide) + ("…" if len(value) > limit else "")
    if isinstance(value, Mapping):
        return {hidden_strings(key, limit, hide): hidden_strings(item, limit, hide) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [hidden_strings(item, limit, hide) for item in value]
    return value


def hidden_tail(text: str, limit: int, hide: Hide) -> str:
    """The last *limit* characters of *text* with its secrets hidden, less when a secret crosses that start."""
    return hide(text[clean_cut(text, max(0, len(text) - limit), hide, keep="tail"):])


def hidden_near(text: str, at: int, hide: Hide) -> bool:
    """Whether *hide* changes anything in the text around *at*."""
    start, end = _window(text, at)
    window = strip_ansi(text[start:end])
    return hide(window) != window


def join_cut(head: str, notice: str, tail: str, secret: bool, hide: Hide) -> str:
    """Head, notice and tail of a cut text. With a *secret* near a cut each side is hidden by itself first: what
    stands in one side, an unclosed quote or ``${``, can keep the rules from seeing a secret in the other."""
    if secret:
        head, tail = hide(strip_ansi(head)), hide(strip_ansi(tail))
    return head + notice + tail


def seal(before: str, shown: str, after: str, hide: Hide) -> str:
    """*shown*, cut out of ``before + shown + after``, without the ends that are part of a secret."""
    before, after = before[-CONTEXT_CHARS - LONG_RUN_CHARS:], after[:CONTEXT_CHARS]
    text = before + shown + after
    end = clean_cut(text, len(before) + len(shown), hide, keep="head") if after else len(text)
    start = clean_cut(text, len(before), hide, keep="tail") if before else 0
    return text[max(start, len(before)):end]


def _window(text: str, at: int) -> tuple[int, int]:
    """What to read around a cut: whole lines, and the private key block the cut is in. The name that makes a value
    a secret (``Cookie:``, ``"password":``) can stand far in front of it, on the same line."""
    floor = max(0, at - CONTEXT_CHARS - LONG_RUN_CHARS)
    far = text[max(0, at - CONTEXT_CHARS):at + CONTEXT_CHARS]
    context = CONTEXT_CHARS if any(cue in far for cue in _PRIVATE_KEY_CUES) else _NEAR_CHARS
    start = max(0, at - context)
    if (cue := text.rfind(_PRIVATE_KEY_CUES[0], floor, start)) >= 0 and "BEGIN" in text[max(floor, cue - 32):cue]:
        start = cue  # an unfinished block: it is longer than the context
    start = max(floor, text.rfind("\n", floor, start) + 1)
    end, limit = min(len(text), at + context), min(len(text), at + CONTEXT_CHARS)
    if end < limit:
        line_end = text.find("\n", end, limit)
        end = line_end if line_end >= 0 else limit
    return start, end


def _candidates(text: str, at: int, start: int, end: int, keep: str) -> Iterator[int]:
    """The cut asked for, then breaks between words at growing distances, then line ends."""
    yield at
    if keep == "head":
        words = [m.end() for m in _BREAK_RE.finditer(text, start, at)][::-1]
        lines = [cut for cut in words if text[cut - 1] == "\n"]
    else:
        words = [m.start() for m in _BREAK_RE.finditer(text, at, end)]
        lines = [cut for cut in words if text[cut] == "\n"]
    for cuts in (words[:4], lines[:4], words[4:], lines[4:]):
        step, index = 1, 0
        for _ in range(_MAX_STEPS):
            if index >= len(cuts):
                break
            yield cuts[index]
            index += step
            step += index // 4
