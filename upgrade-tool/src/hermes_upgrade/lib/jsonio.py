"""Infer conventional JSON layout; never sort object keys.

Mixed separator/escape styles use their most frequent spelling (first breaks ties).
Indent is inferred from indented lines. Nonstandard whitespace, duplicate names and
lexical choices like 1e1 versus 10.0 aren't represented by Python's JSON model.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Style:
    indent: str | int | None
    separators: tuple[str, str]
    ensure_ascii: bool
    trailing_newline: bool


def default_style() -> Style:
    return Style(2, (",", ": "), False, True)


def loads(text: str) -> Any:
    return json.loads(text)


def dumps(obj: Any, style: Style) -> str:
    return json.dumps(obj, indent=style.indent, separators=style.separators,
                      ensure_ascii=style.ensure_ascii) + ("\n" if style.trailing_newline else "")


def _indent(body: str) -> int | str | None:
    if '\n' not in body:
        return None
    votes: Counter[str] = Counter()
    depth = 0
    for line in body.split('\n'):
        code = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
        content = code.lstrip(' \t')
        level = depth - int(content.startswith(('}', ']')))
        prefix = code[:len(code) - len(content)]
        if content and level > 0 and len(prefix) % level == 0:
            unit = prefix[:len(prefix) // level]
            if unit * level == prefix:
                votes[unit] += 1
        depth += code.count('{') + code.count('[') - code.count('}') - code.count(']')
    unit = votes.most_common(1)[0][0] if votes else ''
    return len(unit) if not unit.strip(' ') else unit


def detect_style(text: str) -> Style:
    body = text.strip()
    indent = _indent(body)
    counts: dict[str, Counter[str]] = {",": Counter(), ":": Counter()}
    escaped = literal = 0
    for token in re.finditer(r'"(?:\\.|[^"\\])*"|[,:][ \t]*', body):
        raw = token[0]
        if raw.startswith('"'):
            escaped += sum(1 for m in re.finditer(r"\\u([\da-fA-F]{4})|\\.", raw)
                           if m[1] and int(m[1], 16) >= 128)
            literal += sum(ord(c) >= 128 for c in raw)
        else:
            counts[raw[0]][raw] += 1
    comma, colon = (c.most_common(1)[0][0] if c else fallback
                    for c, fallback in zip(counts.values(), ("," if indent is not None else ", ", ": "),
                                           strict=True))
    return Style(indent, (comma, colon), escaped >= literal, text.endswith("\n"))
