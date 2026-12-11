"""UTF-8 envelope; mixed line endings use the majority style (ties use LF)."""

import codecs
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Text:
    text: str
    bom: bool
    newline: Literal["\n", "\r\n"]
    final_newline: bool


def decode(data: bytes) -> Text:
    s = data.decode("utf-8-sig")
    crlf = s.count("\r\n")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return Text(s, data.startswith(codecs.BOM_UTF8), "\r\n" if 2 * crlf > s.count("\n") else "\n",
                s.endswith("\n"))


def encode(t: Text) -> bytes:
    s = t.text
    if t.final_newline and not s.endswith("\n"):
        s += "\n"
    if not t.final_newline:
        s = s.rstrip("\n")
    return (codecs.BOM_UTF8 if t.bom else b"") + s.replace("\n", t.newline).encode("utf-8")
