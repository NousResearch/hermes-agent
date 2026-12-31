"""Credentials that had a registered value inside them.

The registered exact values (a filled password or card field, a secret-source value) are replaced first, wherever
they occur. A short one, such as a card's expiry month, also occurs by chance inside an unrelated API key. The
placeholder then splits the key, no pattern recognises the halves, and they were shown.
"""

import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator

from agent.redact_control_split import _iter_with_swallowed, _union
from agent.redact_discord import _TAIL, _is_discord_token
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE
from agent.redact_vault_values import REDACTED_VAULT_VALUE
from agent.redaction.exact_stream import _scope, _values

# Patterns, each with a rule for matches to leave out; the rule gets the match and the key's text without placeholders.
Patterns = Iterable[tuple[re.Pattern[str], Callable[[re.Match[str], str], bool] | None]]

_PLACEHOLDER = f"(?:{re.escape(REDACTED_VAULT_VALUE)}|{re.escape(REDACTED_SECRET_SOURCE_VALUE)})"
_PLACEHOLDER_RE = re.compile(_PLACEHOLDER)
_NOT_SHOWN_RE = re.compile(rf"\A{_PLACEHOLDER}+\$|{_PLACEHOLDER}")  # a ``$`` behind the start of a value names no variable
# Zhipu's ``id.secret`` with the id registered: its pattern wants exactly 32 hex digits, which nothing can stand in for.
_AFTER_KEY_ID_RE = re.compile(
    rf"({_PLACEHOLDER}\.(?:[A-Za-z0-9]*(?:{_PLACEHOLDER}[A-Za-z0-9]*)+|[A-Za-z0-9]{{16,}})){_TAIL}")
_KEY_ID_RE = re.compile(r"[0-9a-f]{32}")
# A Discord token's first two parts have a fixed length, which a placeholder does not keep.
_PART = rf"(?:[A-Za-z0-9_-]|{_PLACEHOLDER})"
_DISCORD_RE = re.compile(rf"(?=([MNO]{_PART}{{4,27}}\.{_PART}{{1,7}}\.{_PART}{{8,}}){_TAIL})")
_MIN_SHOWN, _MIN_SHOWN_IN_CONTEXT = 16, 8  # characters of a key besides the placeholder
# What a placeholder counts as. Short where the length decides whether text is a key at all: the usual value inside
# one is a card's expiry, and a longer stand-in would turn names into keys. Long where the surroundings settle it.
_SHORT, _LONG = 4, 24
# The rest of a credential. A quote, a comma or a bracket behind the placeholder ends the value instead.
_VALUE_GOES_ON_RE = re.compile(rf"{_PLACEHOLDER}+(?:_|[^\w\s\"'`\\,;&|<>(){{}}\[\]«])*[^\W_]")


def is_masked(value: str) -> bool:
    """Whether *value* is a marker of an earlier pass, not a placeholder with the rest of a credential attached."""
    return value.startswith("«redacted") and _VALUE_GOES_ON_RE.match(value) is None


def without_placeholders(text: str) -> str:
    """What *text* still shows besides registered values; a placeholder's own letters say nothing about a credential."""
    return _NOT_SHOWN_RE.sub("", text) if "»" in text else text


def _matches(text: str, width: int, find: Callable[[str], Iterable[tuple[re.Match[str], int]]],
             ) -> Iterator[tuple[re.Match[str], int, int]]:
    """Each match *find* yields, with the number of the group that holds its key, when *width* digits stand in for
    every placeholder of *text*, and where its key is in *text*. Matches that touch no placeholder are left out."""
    marks = [m.span() for m in _PLACEHOLDER_RE.finditer(text)]
    starts, shift = [], 0
    for start, end in marks:
        starts.append(start - shift)
        shift += end - start - width

    def in_text(pos: int, side: int) -> int:
        i = bisect_right(starts, pos) - 1
        if i < 0:
            return pos + side
        inside = pos < starts[i] + width
        return marks[i][side] if inside else marks[i][1] + pos - starts[i] - width + side

    for m, group in find(_PLACEHOLDER_RE.sub("0" * width, text)):
        if bisect_right(starts, m.end() - 1) > bisect_right(starts, m.start() - width):
            yield m, in_text(m.start(group), 0), in_text(m.end(group) - 1, 1)


def _is_split_discord_token(token: str) -> bool:
    head = token.partition(".")[0]
    before, split, _ = head.partition("«")
    if not split:
        return _is_discord_token(head)
    # The id's length is lost, but what is left of its start still decodes to digits.
    return len(before) >= 4 and _is_discord_token((before[:len(before) // 4 * 4] + "MDAw" * 6)[:24])


def is_long_id(digits: str) -> bool:
    """Whether a number of :func:`mask_keys_around_values`'s *in_context* match is long by its own digits: a line
    number or a port that is a registered value is not."""
    return len(digits.replace("0" * _LONG, "")) >= 4


def _has_registered_key_id() -> bool:
    return any(_KEY_ID_RE.fullmatch(value) for values in _values(*_scope()) for value in values)


def mask_keys_around_values(text: str, mask: Callable[[str], str], keys: Patterns, in_context: Patterns) -> str:
    """Mask each credential with a placeholder inside. *keys* are recognised by their own shape (key in group 1),
    *in_context* by what stands around the secret (their last group), which a placeholder can also have split.
    Credentials without one are left to the ordinary passes."""
    if "»" not in text or not _PLACEHOLDER_RE.search(text):
        return text
    spans = []
    for patterns, width, least, find in (
            (keys, _SHORT, _MIN_SHOWN, lambda p, probe: ((m, 1) for m in _iter_with_swallowed(p, probe))),
            (in_context, _LONG, _MIN_SHOWN_IN_CONTEXT, lambda p, probe: ((m, m.lastindex) for m in p.finditer(probe)))):
        for pattern, skip in patterns:
            for m, start, end in _matches(text, width, lambda probe: find(pattern, probe)):
                shown = without_placeholders(text[start:end])
                # ``sk-<value>.md`` is no key.
                if len(shown) >= least and not (skip and skip(m, shown)):
                    spans.append((start, end, True))
    spans += [(*m.span(1), True) for m in _DISCORD_RE.finditer(text) if "»" in m[1] and _is_split_discord_token(m[1])]
    after_id = [(*m.span(1), True) for m in _AFTER_KEY_ID_RE.finditer(text) if len(without_placeholders(m[1])) > 8]
    if after_id and _has_registered_key_id():
        spans += after_id
    out, pos = [], 0
    for start, end, _ in _union(spans):
        out += [text[pos:start], mask(text[start:end])]
        pos = end
    return "".join(out) + text[pos:]
