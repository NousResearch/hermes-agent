"""Split a shell command into the commands it runs, so each can be judged on its own."""

from __future__ import annotations

import re
from itertools import islice

from approval.detection.git_discard import with_git_discard
from approval.detection.parser_budget import (
    ParserBudgetExceeded, _scan_backtick_end, _scan_dollar_paren_end, _scan_shell, parser_budget)
from approval.detection.patterns import _SCAN_INCOMPLETE_DESCRIPTION, _iter_dangerous_descriptions
from approval.detection.shell_commands import read_shell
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


def _shell_texts(command: str) -> list[str]:
    """*command* and every text it hands to another shell (``bash -c``, ``eval``, ``su -c``, ssh)."""
    texts = [command]
    for text in texts:  # grows while it is read: read_shell stops three levels down
        texts += [inner for inner, _ in islice(read_shell(text, remote=True), 1, None) if inner not in texts]
    return texts


def detect_chained_command_keys(command: str) -> list[str]:
    """Pattern key of each command in a list, judged on its own; empty for a single command. The
    approval gates require consent for these on top of the first match, so an approved
    ``docker restart`` cannot wave through the ``git push --force`` chained after it, plain or
    inside ``bash -c '...'``."""
    try:
        with parser_budget(command):
            chained = list(dict.fromkeys(
                part for text in _shell_texts(command) for part in _iter_chained_commands(text)))
            if len(chained) == 1:
                return []
            # The newline keeps a long part under the length rule the whole command already passed
            # (_MAX_SEPARATOR_FREE_COMMAND_CHARS applies only to text without a separator).
            firsts = [with_git_discard(part, next(_iter_dangerous_descriptions(part + "\n"), None))
                      for part in chained]
    except (ParserBudgetExceeded, RecursionError):
        return [_SCAN_INCOMPLETE_DESCRIPTION]
    return list(dict.fromkeys(key for key in firsts if key))
