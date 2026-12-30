"""Tool-call arguments with their secrets hidden, for a progress line."""

from __future__ import annotations

import json
import re
from itertools import pairwise
from typing import Any

from agent.redact_structured import _list_item_key, _redact_number, distinct_keys
from agent.redaction.cut import Hide, hidden_head

_MASK = "***"
# What JSON would escape: an escaped quote or line break can keep a rule for names from matching.
_ESCAPED_RE = re.compile(r"""[\s"'\\]""")
_FLAG_RE = re.compile(r"-[\w-]+")
_OPAQUE = "Zx8qLm2Vt5Rw9Kd"  # a value only its place can give away
_KEY_CUES = ("PRIVATE KEY", "Private-Lines:")
_LONG_KEY_LINE_RE = re.compile(r"[A-Za-z0-9+/=]{40,}")  # a path after the first line of a key is shorter
_LINE = object()  # the column of the items that are no rows
_KEY_EDGE_RE = re.compile(r"-----(?:(BEGIN)|END)[A-Z ]*PRIVATE KEY(?: BLOCK)?-----|(Private-Lines:)|Private-MAC:")


def hide_tool_args(args: Any, hide: Hide, *, limit: int | None = None) -> Any:
    """*args* with every string hidden by *hide*, and ``***`` for what only its place gives away
    (``"password": ...``, ``["--token", ...]``). *limit* cuts each string, never through a secret.

    The shown text is always the hidden string itself. The JSON form that names and flags are recognised in only
    decides whether a value is masked, so it can neither keep a secret from the rules nor drop ordinary words."""
    return _walk(args, None, hide, limit)


def _without_key_lines(items: list | tuple) -> list:
    """*items* with ``***`` for the lines of a private key given as a list of lines, or as one field of each row.
    By itself such a line looks like any other base64 text."""
    columns: dict[Any, list[int]] = {}
    for index, item in enumerate(items):
        fields = item if isinstance(item, dict) else {_LINE: item}
        for field, text in fields.items():
            if isinstance(text, str):
                columns.setdefault(field, []).append(index)
    result = list(items)
    for field, rows in columns.items():
        texts = [items[row] if field is _LINE else items[row][field] for row in rows]
        if any(cue in text for text in texts for cue in _KEY_CUES):
            for row in map(rows.__getitem__, _key_lines(texts)):
                result[row] = _MASK if field is _LINE else {**result[row], field: _MASK}
    return result


def _key_lines(texts: list[str]) -> set[int]:
    inside: set[int] = set()
    start, body = None, False
    for index, text in enumerate(texts):
        edges = list(_KEY_EDGE_RE.finditer(text))
        if start is not None:
            if edges and not edges[0].lastindex:
                inside.update(range(start, index + 1))
                start = None
            elif body := body and _LONG_KEY_LINE_RE.fullmatch(text.strip()) is not None:
                inside.add(index)  # no end needed: ``head`` of a key file
        if edges and edges[-1].lastindex:
            # The item with the first line stays readable, unless more of the key follows in it.
            start, body = index + (not text[edges[-1].end():].strip()), True
    return inside


def _walk(value: Any, name: Any, hide: Hide, limit: int | None, number_name: Any = None) -> Any:
    # Numbers in a list follow the name of the list, strings do not (as in redact_structured).
    if isinstance(value, dict):
        names = [hide(k) if isinstance(k, str) else k for k in value]
        return {shown: _walk(v, k, hide, limit, _list_item_key(k) if isinstance(v, (list, tuple)) else k)
                for shown, k, v in zip(distinct_keys(value, names), names, value.values(), strict=True)}
    if isinstance(value, (list, tuple)):
        items = [_walk(v, None, hide, limit, number_name) for v in _without_key_lines(value)]
        for index in _flag_values(value, hide):
            items[index] = _MASK
        return items if isinstance(value, list) else tuple(items)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _redact_number(value, number_name)
    text = value if isinstance(value, str) else str(value)
    if isinstance(name, str) and text and _given_away(json.dumps(name, ensure_ascii=False) + ": ", _ESCAPED_RE.sub(" ", text), hide):
        return _MASK
    if limit is not None and len(text) > limit:
        # No clean cut (one long word with a key in it): then the hidden text is what gets cut.
        return hidden_head(text, limit, hide) or hide(text)[:limit]
    return hide(text)


def _given_away(before: str, text: str, hide: Hide) -> bool:
    """Whether *before*, the JSON in front of *text*, says that *text* is a credential."""
    if hide(f'{before}"{_OPAQUE}"') == f'{before}"{_OPAQUE}"':
        return False
    # Any change counts: in such a place, a text with a secret inside is hidden as a whole.
    return hide(f'{before}"{text}"') != f'{before}"{text}"'


def _flag_values(items: list | tuple, hide: Hide) -> list[int]:
    """Where *items*, read as a command's argument list, hold the value of a credential flag."""
    found, login = [], ""
    for index, (flag, text) in enumerate(pairwise(items), start=1):
        if not (isinstance(flag, str) and isinstance(text, str)):
            continue
        if text == "login" and flag.isalpha():  # ``-p`` is a password only after ``docker login``
            login = f'"{flag}", "login", '
        # The rule takes one word; a line break counts as part of it, as its JSON form does. ``=`` at the end is
        # base64 padding, not a setting like ``id=npmrc``.
        if _FLAG_RE.fullmatch(flag) and " " not in text and _given_away(
                f'[{login}"{flag}", ', _ESCAPED_RE.sub("+", text).rstrip("="), hide):
            found.append(index)
    return found
