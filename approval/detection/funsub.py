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
_BRACE_WORD_RE = re.compile(r"\$\{[^\s|{}][^{}]*\}|\{[^\s{}]*\}")  # `${name}` and `{a,b}`: braces inside a word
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
    found: list[str] = []
    at: int | None = 0
    outer = ""  # the quote open at *at*: a body has quotes of its own, so the scan goes on after it in this one
    while at is not None:
        base, chunk = at - len(outer), outer + text[at:]
        at = None
        for kind, i, _, quote in _scan_shell(chunk, comments=True):
            if kind == "char" and quote != "'" and chunk[i] == "$" and _OPENER_RE.match(chunk, i):
                spans, at = _body_spans(text, base + i)
                found += [command[first:last] for first, last in spans]
                outer = quote or ""
                break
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
                spans, resume = _body_spans(body, match.start())
                found += [body[first:last] for first, last in spans]
    return [body for body in found if body.strip()]


def _body_spans(text: str, opener: int) -> tuple[list[tuple[int, int]], int]:
    """(where the body opened at *opener* may start and end, where to look for the next one). It ends at the ``}``
    standing where a command could start. A brace group or a ``fi }`` leaves room for doubt: then the text up to
    the last ``}`` is a reading too, and the next opener is looked for right after this one."""
    start = opener + (3 if text.startswith("|", opener + 2) else 2)
    last = text.rfind("}", start)
    if last < 0:
        return [], start
    depth, skip, at_command, doubt = 1, start, True, False
    separated = text[start - 1] == "|"
    for kind, i, _, quote in _scan_shell(text, start, last + 1, comments=True):
        if i < skip or kind == "comment":
            continue
        char = text[i] if kind == "char" and quote is None else ""
        if char == "$" and _OPENER_RE.match(text, i):
            depth, skip, at_command, separated = depth + 1, i + 3, True, True
        elif char in ("$", "{") and (word := _BRACE_WORD_RE.match(text, i)):
            skip, at_command = word.end(), False
        elif char == "}" and at_command:
            depth, at_command = depth - 1, False
            if not depth:
                return [(start, i), (start, last + 1)][:1 + doubt], start if doubt else i
        elif char == "}" and not separated and not doubt:
            return [], start  # `${ x }` of a template: bash wants a `;` or newline before the brace
        elif char and char in ";&|\n)":
            at_command, separated = True, separated or char != ")"
        elif not char.isspace() or not char:
            at_command, doubt = False, doubt or char in ("{", "}")
    return [(start, last + 1)], start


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
