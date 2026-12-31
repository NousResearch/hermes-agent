"""The commands bash 5.3 runs inside ``${ cmd; }`` and ``${| cmd; }``, handed to the scanners as text of their own.

The shared lexer reads every ``${`` as a parameter expansion, and stays that way: telling where such a body
ends takes a full shell parser, and a wrong end there would hide the commands after it. Each body is read IN
ADDITION to the command it stands in, like a ``bash -c`` payload, so this can only add findings.
"""

import re

from approval.detection.parser_budget import _scan_shell, charge
from approval.detection.quoted_newlines import _HEREDOC_OPENER_RE, _heredoc_bodies
from approval.detection.shell_heredoc import mask_heredoc_bodies_for_shell_scan

_OPENER = r"\$\{(?=[ \t\n|])"
_OPENER_RE = re.compile(_OPENER)
_TEXT_OPENER_RE = re.compile(r"\\.|" + _OPENER, re.DOTALL)  # in a heredoc body, where a quote is plain text
_PLACEHOLDER_RE = re.compile(r"\$\{\s*[^|;&\n{}\s][^;&|\n{}]*\}")  # `${ x }` of a template: bash wants a `;` or newline
_LITERAL_RE = re.compile(r"\$\{(\|?)([^{}`$]*)\}")


def funsub_bodies(command: str) -> list[str]:
    """The body of each brace substitution *command* runs, those nested in another one included."""
    bodies: list[str] = []
    seen, pending = {command}, [command]
    while pending:
        for body in _outer_bodies(pending.pop()):
            if body not in seen:
                seen.add(body)
                bodies.append(body)
                pending.append(body)
    return bodies


def _outer_bodies(command: str) -> list[str]:
    if not _OPENER_RE.search(command):
        return []
    heredocs = _heredoc_bodies(command)
    script, cursor = [], 0  # *command* with its heredoc bodies blanked: no quote or brace in them counts
    for start, end in heredocs:
        script += [command[cursor:start], re.sub(r"[^\n]", " ", command[start:end])]
        cursor = end
    text = "".join(script) + command[cursor:]
    found, resume = [], 0
    for kind, i, _, quote in _scan_shell(text, comments=True):
        if kind == "char" and quote != "'" and i >= resume and text[i] == "$" and _OPENER_RE.match(text, i):
            start, resume = _body_span(text, i)
            found.append(command[start:resume])
    for start, end in heredocs:
        body = command[start:end]
        if not _OPENER_RE.search(body):
            continue
        charge(len(command))
        opener = [*_HEREDOC_OPENER_RE.finditer(command, 0, start)][-1]
        if opener[0].endswith(("'", '"')) or "\\" in opener[0]:
            # A quoted marker: the body is text, unless a shell reads it.
            if body in mask_heredoc_bodies_for_shell_scan(command, code_consumers=False):
                found += _outer_bodies(body)
            continue
        resume = 0
        for match in _TEXT_OPENER_RE.finditer(body):
            if match[0] == "${" and match.start() >= resume:
                first, resume = _body_span(body, match.start())
                found.append(body[first:resume])
    return [body for body in found if body.strip()]


def _body_span(text: str, opener: int) -> tuple[int, int]:
    """Where the body opened at *opener* starts and ends. It ends at the first ``}`` where a command could
    start; when a brace or comment before that one leaves room for doubt, at the last ``}`` of *text*."""
    start = opener + (3 if text.startswith("|", opener + 2) else 2)
    last = text.rfind("}", start)
    if last < 0 or _PLACEHOLDER_RE.match(text, opener):
        return start, start
    at_command = True
    for kind, i, _, quote in _scan_shell(text, start, last + 1):
        bare = kind == "char" and quote is None
        if bare and at_command and text[i] == "}":
            return start, i if not re.search(r"[{}#]", text[start:i]) else last
        if not (bare and text[i].isspace() and text[i] != "\n"):
            at_command = bare and text[i] in ";&|\n)"
    return start, last


def literal_funsub(word: str, i: int) -> tuple[str, str, int] | None:
    """(the script printing it or "", the literal ``REPLY`` it sets or "", offset after it) of a brace
    substitution at *i* that runs one simple command."""
    match = _LITERAL_RE.match(word, i) if _OPENER_RE.match(word, i) else None
    if match is None:
        return None
    script = match[2].strip().rstrip(";").strip()
    if match[1]:
        return "", script.removeprefix("REPLY=") if script.startswith("REPLY=") else "", match.end()
    return script, "", match.end()
