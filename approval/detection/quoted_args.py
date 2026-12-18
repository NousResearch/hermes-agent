"""Quoted command and option words as the shell passes them (detection-only, no approval state).

The shell removes the quotes in ``rm '-rf' X`` before ``rm`` reads its argv, but the dangerous,
hardline and ``approvals.deny`` patterns anchor flags on whitespace, so the quoted spelling matched
nothing (#131539). This module builds ONE extra detection variant in which a quoted word loses its
quotes only where the shell itself sees a command word or an option word:

- a command word: a word the detector's own command-word walker yields (``k'ill'``, ``sudo 'rm'``);
- an option word: a word whose unquoted text starts with ``-`` (``'-rf'``, ``--'hard'``, ``-r'f'``).

Every other quoted word (file names, ``-name`` patterns, message text, subcommands) keeps its quotes,
so main's verdict holds for it. Heredoc bodies and redirection targets are not words of the command
and stay as written. A word loses its quotes only when its quoted text is plain literal characters, so
the rewrite is the very word the shell passes (``'-rf /'`` stays quoted: unquoted it would split).
Words are told apart by :func:`approval.detection.parser_budget._scan_shell`, the one quote/escape
state machine every detector scanner uses. Main's variants are untouched; this one is scanned in
addition.
"""

import re

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.parser_budget import _scan_shell
from approval.detection.quoted_newlines import _mask_quoted_newlines
from approval.detection.shell_heredoc import heredoc_body_spans

# Unquoted characters that end a shell word.
_WORD_BREAKS = frozenset(" \t\r\n;&|()<>")
# Characters a quote around them never changes (``_SIMPLE_SHELL_LITERAL_RE``'s class in patterns.py).
_LITERAL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./:@%+=,-")
# Unquoted, a command word spelled like these would become an assignment or a reserved word instead of
# the program name the shell runs.
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_RESERVED_WORDS = frozenset(("if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case",
                             "esac", "in", "function", "select", "time", "coproc"))


class _Word:
    """One shell word being read: its output pieces, where its quote characters sit, and whether
    dropping them leaves the same word."""

    __slots__ = ("keys", "pieces", "plain", "quotes", "value")

    def __init__(self, start: int) -> None:
        self.keys = [start]  # offsets that may name this word (a leading `\\<newline>` adds one)
        self.pieces: list[str] = []
        self.quotes: list[int] = []  # indexes into pieces of each quote character
        self.plain = True
        self.value = ""  # the first few characters of the unquoted text

    def text(self, command_words, redirect_target: bool) -> str:
        """The word as written, or without its quotes when it is an option or (per the walker
        *command_words*, asked only here) a command word; a redirection target is a file name."""
        if self.quotes and self.plain and not redirect_target and (
                self.value.startswith("-")
                or (any(key in command_words() for key in self.keys)
                    and not _ASSIGNMENT_RE.match(self.value) and self.value not in _RESERVED_WORDS)):
            for index in self.quotes:
                self.pieces[index] = ""
        return "".join(self.pieces)


def _blank_arithmetic(script: str) -> str:
    """*script* with every ``$((...))`` blanked (offsets kept): its ``<<`` is a shift, not a heredoc."""
    out = list(script)
    for kind, i, j, _ in _scan_shell(script, subst="uq"):
        if kind == "subst" and j is not None and script.startswith("$((", i):
            out[i:j] = " " * (j - i)
        elif kind == "subst" and j is not None:
            body = i + (2 if script.startswith("$(", i) else 1)
            out[body:j - 1] = _blank_arithmetic(script[body:j - 1])
    return "".join(out)


def _rewrite(command: str, command_words, start: int, end: int, out: list[str]) -> bool:
    """Append the script ``command[start:end]`` to *out* with its command and option words unquoted
    and its heredoc bodies as written; False when its words cannot be told apart (an unparsable or
    unterminated heredoc, or a quote left open: the shell rejects those)."""
    script = command[start:end]
    bodies = heredoc_body_spans(_blank_arithmetic(script) if "$((" in script else script) if "<<" in script else []
    if bodies is None:
        return False
    cursor = start
    for body_start, body_end in [*((start + a, start + b) for a, b in bodies), (end, end)]:
        if not _rewrite_words(command, command_words, cursor, body_start, out):
            return False
        # The terminator line is part of the heredoc too: it is never a word of the command.
        terminator_end = command.find("\n", body_end, end) if body_end < end else -1
        terminator_end = end if terminator_end < 0 else terminator_end
        out.append(command[body_start:terminator_end])
        cursor = terminator_end
    return True


def _rewrite_words(command: str, command_words, start: int, end: int, out: list[str]) -> bool:
    """:func:`_rewrite` for a stretch with no heredoc body in it."""
    word: _Word | None = None
    redirect_target, closed = False, True
    for kind, i, j, quote in _scan_shell(command, start, end, subst="uq", comments=True):
        if kind == "char" and quote is None and command[i] in _WORD_BREAKS:
            if word is not None:
                out.append(word.text(command_words, redirect_target))
                word, redirect_target = None, False
            redirect_target = redirect_target or command[i] in "<>"
            out.append(command[i])
            continue
        if kind == "comment" or (word is None and kind == "esc" and command[i + 1] == "\n"):
            out.append(command[i:j])
            continue
        if word is None:
            word = _Word(i)
            if out and out[-1].startswith("\\\n"):
                word.keys.append(i - 2)
        if kind == "quote":
            closed = quote is not None
            word.quotes.append(len(word.pieces))
            word.pieces.append(command[i])
            continue
        if kind == "subst" and j is not None and command.startswith("$((", i):  # arithmetic, not a script
            word.pieces.append(command[i:j])
            word.plain = False
            continue
        if kind == "subst" and j is not None:  # `$(...)` or a backtick span: a script of its own
            body = i + (2 if command.startswith("$(", i) else 1)
            word.pieces.append(command[i:body])
            if not _rewrite(command, command_words, body, j - 1, word.pieces):
                return False
            word.pieces.append(command[j - 1:j])
            word.plain = False
            continue
        word.pieces.append(command[i:j])
        char = command[i + 1] if kind == "esc" else command[i]
        if quote is not None and (kind == "esc" or char not in _LITERAL_CHARS) or char in "$`":
            word.plain = False
        if len(word.value) < 64 and not (kind == "esc" and char == "\n"):
            word.value += char
    if word is not None:
        out.append(word.text(command_words, redirect_target))
    return closed


def unquoted_word_variant(command: str, command_word_spans, normalize, mark_starts) -> str:
    """*command* with its quoted command and option words unquoted (``rm '-rf' X``, ``kill -9 '-1'``,
    ``git reset "--hard"``), normalized and start-marked like main's faithful variant; ``""`` when
    nothing unquotes or the words cannot be told apart. *command_word_spans*, *normalize* and
    *mark_starts* are the detector's own command-word walker, normalizer and command-start marker."""
    if "'" not in command and '"' not in command:
        return ""
    bodies = heredoc_body_spans(_blank_arithmetic(command) if "$((" in command else command)
    if bodies is None:
        return ""
    # Body text is not words of the command: blank it (line count and terminator lines kept) so its quotes
    # cannot desync the walker, then expand `$'..'` words the body hid from the caller's expansion. Bodies
    # nested in a substitution are found again when it is rewritten. Main's variants still read every body.
    blanked = list(command)
    for body_start, body_end in bodies:
        blanked[body_start:body_end] = [ch if ch == "\n" else " " for ch in command[body_start:body_end]]
    scanned = _mask_quoted_newlines(expand_ansi_c_quotes("".join(blanked)))
    words: list[frozenset[int]] = []

    def command_words() -> frozenset[int]:
        if not words:
            words.append(frozenset(word_start for word_start, _, _ in command_word_spans(scanned)))
        return words[0]

    pieces: list[str] = []
    # Unquoting only drops quote characters, so an unchanged length means nothing was unquoted.
    if not _rewrite(scanned, command_words, 0, len(scanned), pieces) or len(unquoted := "".join(pieces)) == len(scanned):
        return ""
    return normalize(mark_starts(unquoted, marker=" \n"))
