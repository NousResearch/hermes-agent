"""UTF-8 envelope. Match unchanged lines in order; retain their physical endings.

New lines use the most frequent source ending (ties: LF, CRLF, CR). A one-for-one
replacement inherits the old ending. Only CR/LF delimit lines, never Unicode separators.
"""

import codecs
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Literal

type Ending = Literal["\n", "\r\n", "\r"]
_END = re.compile(r'\r\n|[\r\n]')


def physical_lines(text: str) -> list[str]:
    start = 0
    lines = []
    for match in _END.finditer(text):
        lines.append(text[start:match.end()])
        start = match.end()
    if start < len(text):
        lines.append(text[start:])
    return lines


def dominant_ending(text: str) -> Ending:
    counts = Counter(_END.findall(text))
    return max(('\n', '\r\n', '\r'), key=lambda end: counts[end])


@dataclass(frozen=True, slots=True)
class Text:
    text: str
    bom: bool
    newline: Ending
    final_newline: bool
    _source: str = field(default='', repr=False, compare=False)


def decode(data: bytes) -> Text:
    source = data.decode('utf-8-sig')
    return Text(_END.sub('\n', source), data.startswith(codecs.BOM_UTF8), dominant_ending(source),
                source.endswith(('\r', '\n')), source)


def encode(t: Text) -> bytes:
    text = t.text
    if t.final_newline and not text.endswith('\n'):
        text += '\n'
    if not t.final_newline:
        text = text.rstrip('\n')
    prefix = codecs.BOM_UTF8 if t.bom else b''
    if text == _END.sub('\n', t._source):
        return prefix + t._source.encode('utf-8')
    old = physical_lines(t._source)
    bodies = [line.rstrip('\r\n') for line in old]
    new = physical_lines(text)
    endings = [t.newline if line.endswith('\n') else '' for line in new]
    changed = [line.removesuffix('\n') for line in new]
    for op, a, b, x, z in SequenceMatcher(None, bodies, changed, autojunk=False).get_opcodes():
        if op == 'equal' or (op == 'replace' and b - a == z - x):
            for i, j in zip(range(a, b), range(x, z), strict=True):
                if endings[j] and (end := old[i][len(bodies[i]):]):
                    endings[j] = end
    body = ''.join(v + end for v, end in zip(changed, endings, strict=True))
    return prefix + body.encode('utf-8')
