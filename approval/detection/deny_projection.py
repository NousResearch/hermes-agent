"""``approvals.deny`` executable projections (moved out of :mod:`approval.detection.patterns`, size cap).

The deny matcher reads each command twice: the floors' detection variants and these projections,
which put every executable word (and the argv an ``env -S`` string, a ``-c`` payload or ``eval``
code would run) at the start of a candidate the user's globs are matched against.
"""

import os
import re

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.env_split import _env_split_payload
from approval.detection.fetch_exec import heredoc_scan_sources
from approval.detection.git_options import GIT_GLOBAL_OPTIONS_WITH_VALUE
from approval.detection.parser_budget import _scan_shell
from approval.detection.patterns import (
    _MAX_EVAL_NESTING, _SHELL_NAMES_RE, _SHELL_REDIRECTION_RE, _deobfuscate_shell_word_for_detection,
    _iter_shell_command_word_spans, _nested_payloads, _normalize_command_for_detection, _read_shell_word,
    _shell_command_segment, _shell_segment_tokens, _skip_shell_whitespace,
)

# Characters of projected payloads (env -S, -c, eval) the deny walk reads, per character of the command:
# each payload is rescanned whole, so a chain of carriers (`env -S '${A}' ` repeated) is quadratic without it. One
# whole-command read per supported nesting level (and one more), so a benign eval or -c chain at the limit is read through.
_DENY_PROJECTION_WORK_PER_CHAR = _MAX_EVAL_NESTING + 1


# With these git prints its help or version and runs no subcommand.
_GIT_PRINT_OPTIONS = ("-h", "--help", "-v", "--version")
_REDIRECTION_RE = re.compile(rf"&>>?|{_SHELL_REDIRECTION_RE.pattern}")


def _dequoted_escape(char: str, quote: str | None) -> str:
    """What a backslash escape leaves after shell quote removal."""
    return char if quote is None or char in '$`"\\' else "\\" + char


def _squeezed_and_dequoted(text: str) -> tuple[str, str]:
    """*text* with unquoted inter-word whitespace collapsed (quoted prose is data), as typed and after quote removal."""
    parts, bare = [], []
    for kind, i, j, quote in _scan_shell(text):
        if kind == "char" and quote is None and text[i].isspace():
            if not parts or parts[-1] != " ":
                parts.append(" ")
                bare.append(" ")
        elif text[i:j] != "\\\n":  # the shell drops a line continuation
            parts.append(text[i:j])
            # Quote removal as the shell performs it, so `git "status"` meets a `git status` rule.
            if kind == "esc":
                bare.append(_dequoted_escape(text[i + 1], quote))
            elif kind != "quote":
                bare.append(text[i:j])
    return "".join(parts), "".join(bare)


def _read_argument(segment: str, pos: int) -> tuple[int, int, str]:
    """The next argument after *pos*, past the redirections and lone line continuations the shell drops."""
    target = False  # the next word is a redirection's target
    while True:
        redirection = _REDIRECTION_RE.match(segment, _skip_shell_whitespace(segment, pos))
        if redirection:
            pos, target = redirection.end(), True
            continue
        start, pos, word = _read_shell_word(segment, pos, subst="uq")
        if word and not word.replace("\\\n", ""):
            continue
        if not target:
            return start, pos, word
        target = False


def _git_subcommand_start(segment: str, pos: int) -> int:
    """Where git's subcommand starts, past the global options after *pos* (`git -C <dir> --no-pager push`)."""
    first = pos
    while True:
        start, pos, word = _read_argument(segment, pos)
        option = _deobfuscate_shell_word_for_detection(word)
        if option in _GIT_PRINT_OPTIONS:
            return first
        if not option.startswith("-"):
            return start
        if option in GIT_GLOBAL_OPTIONS_WITH_VALUE:
            _, pos, _ = _read_argument(segment, pos)


def _deny_projection_variants(command: str, capped: list[str]):
    """Executable projections for ``approvals.deny``, added to the floors' detection variants (which keep
    whole-input matching for existing globs) without reparsing normalized argument data.

    Projections parse the original quote state, preserve path-specific rules, and fold only the
    executable basename (never arbitrary argument paths). A source left unread (eval nested past
    the limit, the projection work spent) is appended to *capped*: the caller must refuse it.
    """
    # Heredoc bodies are masked first, then ANSI-C expanded: `$'...'` inside a body is literal data.
    roots = list(dict.fromkeys(
        expand_ansi_c_quotes(source) for source in heredoc_scan_sources(command, _SHELL_NAMES_RE, floors=True)))
    pending = [(source, 0) for source in roots]
    seen, work = set(), _DENY_PROJECTION_WORK_PER_CHAR * len(command) + 1024
    while pending:
        source, eval_depth = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        if source not in roots:
            work -= len(source)
            if work < 0:
                capped.append(source)
                return
        for start, end, word in _iter_shell_command_word_spans(source):
            segment = _shell_command_segment(source, start)
            executable = _deobfuscate_shell_word_for_detection(word)
            tail = segment[end - start:]
            # `git -C <dir> push` is the `git push` a rule names: the arguments from the subcommand on are matched too.
            is_git = os.path.basename(executable).lower() == "git"
            subcommand = _git_subcommand_start(segment, end - start) - (end - start) if is_git else 0
            # Read apart: an option value's nested quotes must not leave a quote open in the subcommand's arguments.
            options, rest = _squeezed_and_dequoted(tail[:subcommand]), _squeezed_and_dequoted(tail[subcommand:])
            tails = [(options[0] + rest[0], options[1] + rest[1])]
            if rest[0] and options[0].strip():
                tails.append((" " + rest[0], " " + rest[1]))
            for name in dict.fromkeys((executable, os.path.basename(executable))):
                for typed, dequoted in tails:
                    candidate = name + typed
                    yield candidate
                    yield name + dequoted
                    # Apply the existing text matching semantics only AFTER locating
                    # executable positions; never parse its rewritten quotes again.
                    yield _normalize_command_for_detection(candidate)
            if os.path.basename(executable) == "env":
                tokens = _shell_segment_tokens(segment, 0)
                if tokens:
                    # An unresolvable ${NAME} still splits into the argv env runs.
                    payload = _env_split_payload(tokens, unresolved=True, capped=capped)
                    if payload:
                        pending.append((payload, eval_depth))
        # -c payloads and eval code; eval nesting is bounded as on the floors, and *capped* records a source
        # whose deeper eval code was not projected so the caller can refuse it.
        pending.extend(_nested_payloads(source, eval_depth, capped))
