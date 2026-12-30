"""Span-keeping shell word lexer for the approval detector's quoted-grep-operand handling.

Moved verbatim from :mod:`approval.detection.patterns` (size ratchet); see `_quoted_grep_pattern_spans` there.
"""

import re

from approval.detection.parser_budget import _scan_shell
from hermes_platform.host import facts

# Wholly single-quoted operand, allowing \' / "'" apostrophe joins (as expand_ansi_c_quotes emits).
_INERT_SINGLE_QUOTED_RE = re.compile(r"(?:'[^']*'|\\'|\"'\")+")
# cmd and PowerShell take a backslash literally, and ssh hands its text to a remote shell that may be
# either. Matched with quotes removed and backslashes both dropped and turned into `/`, so `c\md`,
# `"cmd"` and `C:\Windows\System32\cmd.exe` count. A directory (`~/.ssh/config`, `./cmd/x`), a URL scheme
# (`ssh://`) and a file extension (`build.cmd`) run nothing.
_LITERAL_BACKSLASH_SHELL_RE = re.compile(r"(?i)(?<![\w.-])(?:cmd|comspec|pwsh(?:-preview)?|powershell|(?:auto)?ssh|plink|mosh|psexec(?:64)?|winrs)(?![\w/-]|:/)")


def _names_literal_backslash_shell(text: str) -> bool:
    """True when *text* names cmd, PowerShell or ssh, which may run it with backslashes literal."""
    unquoted = re.sub(r"""['"]""", "", text)
    return any(_LITERAL_BACKSLASH_SHELL_RE.search(unquoted.replace("\\", sep)) for sep in ("", "/"))


def _backslash_may_be_literal(text: str) -> bool:
    """True when a backslash of *text* may be a plain character to the shell that reads it. On Windows a typed
    `!cmd` line runs in cmd, and no word of the text says so."""
    return facts.os_family() == "win32" or _names_literal_backslash_shell(text)


# A command word expanded at run time (`${C}md`, `$SHELL_BIN`, `[c]md`, `c{m..m}d`), not a `[` / `[[` test
# or a `{` group.
_BUILT_WORD_RE = re.compile(r"[$`*?]|\[(?!\[?$)|\{(?!$)")
# Only the directory is: `"$HOME/bin/grep"`.
_BUILT_DIRECTORY_RE = re.compile(r"""(?:(?:["'\w.~+-]|\$\w++|\$\{\w++\})*+/)++["'\w.+-]++""")


def _built_program_commands(text: str, preserved: str, command_words) -> list[str]:
    """Normalized commands of *preserved* whose program name is built at run time and so may be cmd,
    PowerShell or ssh. Bash still splits the arguments, so only that command needs their reading of
    `\\"`; doing it on the whole text would rescan long scripts. *command_words* (a budgeted scan of
    *preserved*) runs only when *text* has an escaped quote."""
    from approval.detection.patterns import _normalize_command_for_detection, _shell_command_segment
    if not re.search(r"""\\["']""", text):
        return []
    return [_normalize_command_for_detection(_shell_command_segment(preserved, start))
            for start, _, word in command_words() if _BUILT_WORD_RE.search(word) and not _BUILT_DIRECTORY_RE.fullmatch(word)]


def unescape_quoted_expansions(text: str) -> str:
    """*text* with the backslash of each double-quoted ``\\$`` / ``\\``` dropped, as the shell passes the word
    on. ``shlex`` only drops it before a quote or a backslash, so the payload of ``sh -c "\\$(cmd)"`` kept an
    escaped ``$`` and its substitution read as literal text."""
    if "\\$" not in text and "\\`" not in text:
        return text
    return "".join(text[i + 1] if kind == "esc" and quote == '"' and text[i + 1] in "$`" else text[i:j]
                   for kind, i, j, quote in _scan_shell(text))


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
        # Only a wholly single-quoted operand is inert shell data. Double-quoted or unquoted pieces
        # (including concatenated forms like `'a'"$(rm -rf /)"'b'`) still execute substitutions.
        if raw.startswith("'"):
            inert = bool(_INERT_SINGLE_QUOTED_RE.fullmatch(raw))
        elif "='" in raw:
            prefix, _, rhs = raw.partition("=")
            inert = prefix.startswith("-") and bool(_INERT_SINGLE_QUOTED_RE.fullmatch(rhs))
        else:
            inert = False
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
