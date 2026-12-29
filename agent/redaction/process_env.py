"""Commands that print a running process's environment (moved from agent.redact).

``ps e`` / ``ps eww`` (BSD-style letters, Linux and macOS) and macOS ``ps -E`` append each process's
environment to its command line; ``/proc/<pid>/environ`` is that environment as a file. Both print
what ``env`` prints. ``ps -e`` / ``-ef`` select every process and are not environment dumps.
"""

from __future__ import annotations

import re

from agent.redaction.file_reads import _PATTERN_FIRST_COMMANDS

# The process id may be looked up inline (``/proc/$(pgrep app)/environ``), which splits into several words.
_PROC_ENVIRON_RE = re.compile(r"(?<![\w./~}-])/proc/(?:\d+|self|\$\w+|\$\{\w+\}|\$\([^()]*\))/environ(?![\w./-])")
# Another user's process is read through these; their short options that take a value.
_WRAPPER_VALUE_OPTIONS = {"sudo": "ughpCDRTUrt", "doas": "uC"}
# ``ps`` options that take a value: a column or user name (``-o user``) is no BSD flag letter.
_PS_VALUE_OPTIONS = "opuUCgGtOkq"
_PATTERN_OPTION_RE = re.compile(r"--(?:reg|fil|exp)|-[A-Za-z]*[ef]")
# ``/proc/$(pgrep -f app | head -1)/environ``: the pipe splits the path over two pipeline segments.
_PIPED_LOOKUP_RE = re.compile(r"(?<![\w./~}-])/proc/\$\([^()]*[|;&][^()]*\)/environ(?![\w./-])")


def looks_up_environ_through_a_pipe(command: str) -> bool:
    """True when ``command`` names ``/proc/<pid>/environ`` with a ``$(...)`` for the pid that holds a pipe."""
    return bool(_PIPED_LOOKUP_RE.search(command))


def _value_is_next_word(option: str, values: str) -> bool:
    """``-u root`` and ``-fu root`` take the next word; in ``-uroot`` the value is the rest of the option."""
    first = next((at for at, letter in enumerate(option) if letter in values), None)
    return first == len(option) - 1 and not option.startswith("--")


def _ps_prints_environment(args: list[str]) -> bool:
    value_next = False
    for arg in args:
        if value_next or arg.startswith("--"):
            value_next = False
        elif arg.startswith("-"):
            if "E" in arg:
                return True
            value_next = _value_is_next_word(arg, _PS_VALUE_OPTIONS)
        elif arg.isalpha() and "e" in arg:
            return True
    return False


def prints_process_environment(tokens: list[str]) -> bool:
    """True when the command ``tokens`` (one segment of a pipeline, quotes removed) prints a process's environment."""
    values = _WRAPPER_VALUE_OPTIONS.get(tokens[0].rsplit("/", 1)[-1])
    at = 0 if values is None else 1
    while values is not None and at < len(tokens) and tokens[at].startswith("-"):
        at += 2 if _value_is_next_word(tokens[at], values) else 1
    if tokens[at:] and tokens[at].rsplit("/", 1)[-1] == "ps":
        return _ps_prints_environment(tokens[at + 1:])
    # A filter's pattern is not the file it reads (``grep /proc/self/environ notes.md``), unless an option gave
    # the pattern and every other word is a file.
    words = [word for word in tokens[1:] if not word.startswith("-")]
    if (tokens[0].rsplit("/", 1)[-1].lower() in _PATTERN_FIRST_COMMANDS and len(words) > 1
            and not any(_PATTERN_OPTION_RE.match(word) for word in tokens[1:])):
        tokens = words[1:]
    return bool(_PROC_ENVIRON_RE.search(" ".join(tokens)))
