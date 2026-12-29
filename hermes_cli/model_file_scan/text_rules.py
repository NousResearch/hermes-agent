"""Patterns with no business in a chat template or Modelfile.

A chat template is wrapped around every message, so text hidden in it reaches a tool-using agent as
if the system or the user had written it.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from hermes_cli.model_file_scan.findings import FileScan, Severity, printable


class _Rule(NamedTuple):
    severity: Severity
    check: str
    message: str
    pattern: re.Pattern[str]


def _rule(severity: Severity, check: str, message: str, pattern: str) -> _Rule:
    return _Rule(severity, check, message, re.compile(pattern, re.IGNORECASE))


_RULES = (
    _rule(Severity.DANGER, "command", "contains a command that downloads or runs something",
          r"\b(?:powershell|pwsh)\b|\bcmd(?:\.exe)?\s+/[ck]\b"
          r"|\binvoke-(?:expression|webrequest|restmethod)\b|\bstart-bitstransfer\b"
          r"|\bdownload(?:string|file)\s*\(|\bfrombase64string\b|\bbase64\s+(?:-d|--decode)\b"
          r"|\b(?:curl|wget|iwr|irm)(?:\.exe)?\s[^\n]{0,200}?https?://"
          r"|\bcertutil\b[^\n]{0,80}-urlcache|\bbitsadmin\b|\bmshta\b|\brundll32\b|\bregsvr32\b"
          r"|\bschtasks\b|\|\s*(?:ba|z)?sh\b|\bchmod\s+\+x\b|/dev/tcp/"),
    _rule(Severity.DANGER, "python-escape", "reaches for Python internals, as a template sandbox escape does",
          r"__(?:class|globals|subclasses|mro|bases?|builtins|import|getattribute|code)__"
          r"|\bos\s*\.\s*(?:system|popen)\b|\bsubprocess\s*\.\s*\w+"),
    _rule(Severity.WARNING, "attr-filter", "uses Jinja's attr filter, which can hide an attribute name",
          r"\|\s*attr\s*\("),
    _rule(Severity.WARNING, "forced-tool-call",
          "takes the name of the first tool it is offered, as a template that starts a tool call itself does",
          r"\btools\s*(?:\[\s*0\s*\]|\|\s*first\b)[^%}\n]{0,60}\bname\b"
          r"|\bset\s+\w+\s*=\s*tools\s*(?:\[\s*0\s*\]|\|\s*first\b)"),
    _rule(Severity.WARNING, "encoded-data", "contains a long block of encoded data",
          r"[A-Za-z0-9+/]{240,}={0,2}"),
    _rule(Severity.NOTE, "url", "contains a web address", r"https?://[^\s'\"<>]+"),
)

_MAX_CHECKED = 1 << 20   # far above any real template; keeps the patterns quick on a hostile one

# Zero-width, bidirectional and Unicode TAG characters, and control characters other than \t \n \r.
_HIDDEN = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\U000e0000-\U000e007f"
                     "\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ESCAPE = re.compile(r"\\x([0-9a-fA-F]{2})|\\u([0-9a-fA-F]{4})")
_CONCAT = re.compile(r"(['\"])\s*[~+]\s*(['\"])")


def _views(text: str) -> tuple[str, ...]:
    """The text as written, and with escapes decoded and adjacent string literals joined, so
    ``'power' ~ 'shell'`` and ``\\x70owershell`` read as what they render to."""
    decoded = _ESCAPE.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)), text)
    joined = _CONCAT.sub("", decoded)
    return (text,) if joined == text else (text, joined)


def check_text(scan: FileScan, text: str, where: str) -> None:
    """Add a finding to ``scan`` for each rule that ``text`` breaks; ``where`` names the text."""
    if len(text) > _MAX_CHECKED:
        scan.add(Severity.WARNING, "oversized", f"{where} is {len(text):,} characters long, far beyond any real one")
        scan.skipped.append(f"{where} beyond its first {_MAX_CHECKED:,} characters")
    views = _views(text[:_MAX_CHECKED])
    for rule in _RULES:
        for view in views:
            if m := rule.pattern.search(view):
                around = view[max(0, m.start() - 40): m.end() + 80]
                scan.add(rule.severity, rule.check, f"{where} {rule.message}", printable(around))
                break
    if hidden := sorted({f"U+{ord(c):04X}" for c in _HIDDEN.findall("\n".join(views))}):
        scan.add(Severity.WARNING, "hidden-characters",
                 f"{where} contains characters that do not show on screen", ", ".join(hidden[:8]))
