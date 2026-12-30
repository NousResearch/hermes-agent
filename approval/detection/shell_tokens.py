"""Shell word lexers for the approval detector: a span-keeping one for its quoted-grep-operand handling and
:func:`words_without_redirections` for tools whose first operand matters.

The first was moved verbatim from :mod:`approval.detection.patterns` (size ratchet); see `_quoted_grep_pattern_spans` there.
"""

import re

from approval.detection.parser_budget import _scan_shell


def _backtick_end_from(segment: str, i: int) -> int | None:
    """Index of the backtick closing the one opened at ``i``, or None when none follows."""
    j = segment.find("`", i + 1)
    while j != -1 and segment[j - 1] == "\\":
        j = segment.find("`", j + 1)
    return None if j == -1 else j


def _shell_tokens_with_spans(segment: str, start: int):
    """Return shell words as ``(value, start, end, quoted)`` or ``None`` on malformed quoting.
    Deliberately small lexer that never expands shell syntax; it exists to keep source spans (which
    ``shlex`` does not expose) for deciding which quoted grep operand is data, not another command.

    Lexing stops at the end of the simple command that begins at *start*: an unquoted ``;``, ``|``,
    ``&`` or newline, or the ``)`` / backtick that closes the substitution the command sits inside.
    Without that, a grep nested as ``"$(grep … | cut …)"`` was lexed together with the enclosing
    command's closing quote, read as unbalanced quoting, and reported as a hardline block (546
    blocked turns in one run, every one a false positive; ``sed -n "$(grep -n X f | cut -d: -f1),+3p" f``
    is the canonical shape)."""
    tokens, value, token_start, quote = [], [], None, None
    depth = 0  # $(...) nesting opened AFTER start; a closer at depth 0 ends the enclosing substitution
    # A backtick opened AFTER start is an operand substitution (``grep -e `cmd` f``); the matching
    # closer belongs to it, not to an enclosing backtick the command might sit inside.
    in_backtick = False

    def flush(end: int) -> None:
        raw = segment[token_start:end]
        # Only a wholly single-quoted operand is inert shell data. Double quotes still execute $()
        # and backticks; unquoted substitutions do too.
        inert = (raw.startswith("'") and raw.endswith("'")) or ("='" in raw and raw.endswith("'"))
        tokens.append(("".join(value), token_start, end, inert))

    end_at = len(segment)
    for kind, i, _, _ in _scan_shell(segment, start):
        ch = segment[i]
        if kind == "char" and not quote:
            if ch.isspace() and ch != "\n":
                if token_start is not None:
                    flush(i)
                    value, token_start = [], None
                continue
            if segment.startswith("$(", i):
                depth += 1
            elif ch == "`":
                if in_backtick:
                    in_backtick = False
                elif depth == 0 and _backtick_end_from(segment, i) is None:
                    end_at = i  # unmatched: it closes the substitution this command sits inside
                    break
                else:
                    in_backtick = True
            elif ch == ")":
                if depth == 0:
                    end_at = i
                    break
                depth -= 1
            elif ch in ";|&\n":
                end_at = i
                break
        if token_start is None:
            token_start = i
        if kind == "quote":
            quote = None if quote else ch
        elif kind == "esc":
            value.append(segment[i + 1])
        elif ch == "\\" and not quote:
            return None  # dangling backslash
        else:
            value.append(ch)
    if quote:
        return None
    if token_start is not None:
        flush(end_at)
    return tokens


# `>>`, `<<<` and `<>` match as several operators before one target. `<(` and `>(` open a process substitution, which is a word.
_REDIRECT_OPERATOR_RE = re.compile(r"&>|[<>]&-?|>\||[<>](?!\()")
_REDIRECT_DESCRIPTOR_RE = re.compile(r"\d+|\{[A-Za-z_]\w*(?:\[[^\]]+\])?\}")  # `2>F`, `{fd}>F`, `{fds[0]}>F`


def _process_substitution_end(command: str, start: int) -> int:
    """Offset after the ``)`` that closes the ``<(`` / ``>(`` at *start*, or the end of *command*."""
    depth = 0
    for kind, i, j, quote in _scan_shell(command, start + 1, subst="uq", brace=True, comments=True):
        if kind == "char" and quote is None:
            depth += (command[i] == "(") - (command[i] == ")")
            if depth == 0:
                return j
    return len(command)


def words_without_redirections(command: str, start: int) -> list[str]:
    """The words the simple command at *start* receives: quotes removed, and each redirection (descriptor, operator
    and target) left out, as the shell does. A quoted ``>`` is a word like any other. A process substitution becomes
    the kind of path the shell passes for it, and a ``$(...)`` or backtick stays in one piece. Empty when a quote
    outside them is not closed."""
    words: list[str] = []
    value: list[str] = []
    word_start: int | None = None
    is_target = in_quotes = False
    resume = start  # steps before it belong to an operator or a process substitution already read

    def end_word() -> None:
        nonlocal word_start, is_target
        if word_start is not None:
            if not is_target:
                words.append("".join(value))
            is_target = False
        word_start = None
        value.clear()

    for kind, i, j, quote in _scan_shell(command, start, subst="uq", brace=True, comments=True):
        if i < resume:
            continue
        text = command[i:j]
        if kind == "comment":
            break
        if kind == "char" and quote is None:
            if operator := _REDIRECT_OPERATOR_RE.match(command, i):
                if word_start is not None and operator[0] != "&>" and _REDIRECT_DESCRIPTOR_RE.fullmatch(command, word_start, i):
                    word_start = None
                end_word()
                is_target, resume = not operator[0].endswith("-"), operator.end()  # `2>&-` has no target
                continue
            if text in " \t\r":
                end_word()
                continue
            if text in ";&|\n)`":
                break
            if text in "<>":
                text, resume = "/dev/fd/63", _process_substitution_end(command, i)
        elif kind == "quote":
            in_quotes, text = not in_quotes, ""
        elif kind == "esc" and (quote is None or text[1] in '"\\$`'):
            text = text[1]
        if word_start is None:
            word_start = i
        value.append(text)
    end_word()
    return [] if in_quotes else words
