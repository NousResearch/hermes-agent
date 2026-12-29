"""Split a shell command into the commands it runs, so each can be judged on its own."""

from __future__ import annotations

import re

from approval.detection.parser_budget import _scan_backtick_end, _scan_dollar_paren_end, _scan_shell
from approval.detection.shell_heredoc import heredoc_body_spans

_HEREDOC_SUBST_RE = re.compile(r"\\.|\$\(|`", re.DOTALL)


def _iter_heredoc_substitutions(body: str):
    """Yield each ``$(...)`` and backtick body in heredoc text, where quotes are ordinary characters."""
    pos = 0
    while opener := _HEREDOC_SUBST_RE.search(body, pos):
        pos = opener.end()
        if opener[0][0] == "\\":
            continue
        scan_end = _scan_backtick_end if opener[0] == "`" else _scan_dollar_paren_end
        close = scan_end(body, opener.start())
        if close is not None:
            yield body[pos:close - 1]
            pos = close


def _iter_chained_commands(command: str):
    """Yield each command of a list or pipeline, and of every ``$(...)``, backtick and ``<(...)`` body.
    A command with such a body is also yielded with the body blanked, so neither hides the other.
    Heredoc text stays with the command that reads it."""
    bodies = heredoc_body_spans(command) or []
    for begin, end in heredoc_body_spans(command, expanding_only=True) or []:
        for inner in _iter_heredoc_substitutions(command[begin:end]):
            yield from _iter_chained_commands(inner)
    outer = list(command)
    start = resume = 0
    for kind, i, j, quote in _scan_shell(command, comments=True, subst="uq"):
        plain = kind == "char" and quote is None
        pair = command[i:i + 2]
        opens = kind == "subst" or (plain and pair in ("<(", ">("))
        if i < resume or not (opens or (plain and command[i] in ";&|\n")):
            continue
        if any(begin - 1 <= i < end for begin, end in bodies):
            continue
        if opens:
            close = j if kind == "subst" else _scan_dollar_paren_end(command, i)
            if close is not None:
                yield from _iter_chained_commands(command[i + (1 if command[i] == "`" else 2):close - 1])
                outer[i:close] = "_" * (close - i)
                resume = close
            continue
        if (command[i] in "&|" and command[i - 1:i] in ("<", ">")) or pair == "&>":
            continue  # part of a redirect
        yield from dict.fromkeys((command[start:i], "".join(outer[start:i])))
        start = resume = i + 2 if pair in ("&&", "||", "|&") else j
    yield from dict.fromkeys((command[start:], "".join(outer[start:])))
