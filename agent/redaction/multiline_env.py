"""``NAME="..."`` assignments whose quoted secret spans several lines.

The single-line rules stop at the first line and leave the rest of the secret visible, so this runs before them.
"""

from __future__ import annotations

import re
from typing import Callable

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

# A blank line, a line that is itself ``NAME=``, or a "closing" quote in the middle of a line (``doesn't``)
# means the quote never closed and what follows is ordinary text. ``EfGh5678==`` and ``Zm9v="`` are the end of
# wrapped base64, not a name.
_NEWLINE = (rf"\n(?![ \t]*{_LINE_NUMBER_GUTTER}"
            r"(?:\r?\n|(?:export[ \t]+)?\w+=(?!=|[\"']?[ \t]*(?:\r?\n|\Z))))")
_VALUE = (rf"(?:\"(?=(?:\\.|[^\"\n\\])*\\?\n)(?P<dq>(?:\\[\s\S]|{_NEWLINE}|[^\"\n\\])++)\""
          rf"|'(?=[^'\n]*\n)(?P<sq>(?:{_NEWLINE}|[^'\n])++)')(?=[ \t]*(?:[\r\n;&|)#]|\Z))")
_ASSIGN_RE = re.compile(rf"(?<![A-Za-z0-9_])(?P<name>[A-Za-z_]\w{{0,100}}+)(?P<eq>\s*=\s*){_VALUE}")
# Script output: only a whole ``NAME="..."`` record, never an assignment in printed source.
_DUMP_RE = re.compile(rf"^(?P<name>(?:export[ \t]+)?[A-Z][A-Z0-9_]*+)(?P<eq>=){_VALUE}", re.MULTILINE)
_LINE_RE = re.compile(rf"([ \t]*{_LINE_NUMBER_GUTTER})(.*?)(\r?)")


def redact_multiline_env(text: str, mask: Callable[[str], str], should_redact: Callable[..., bool],
                         *, dump_only: bool = False, source_code: bool = False) -> str:
    """Mask each such value through its closing quote, line by line so line numbers stay right.
    *should_redact* is the shared key/value gate. Source code keeps its assignments."""
    if source_code or "\n" not in text:
        return text

    def _sub(m: re.Match[str]) -> str:
        quote, value = ('"', m["dq"]) if m["dq"] else ("'", m["sq"])
        if not should_redact(m["name"].split()[-1], value, check_keyword=True):
            return m[0]
        first, *rest = value.split("\n")
        lines = [mask(first) if first.strip() else first]
        for line in rest:
            parts = _LINE_RE.fullmatch(line)
            gutter, body, end = parts.groups() if parts else ("", line, "")
            lines.append(f"{gutter}{'***' if body else ''}{end}")
        return f"{m['name']}{m['eq']}{quote}" + "\n".join(lines) + quote

    return (_DUMP_RE if dump_only else _ASSIGN_RE).sub(_sub, text)
