"""Commands that print a running process's environment (moved from agent.redact).

``ps e`` / ``ps eww`` (BSD-style letters, Linux and macOS) and macOS ``ps -E`` append each process's
environment to its command line; ``/proc/<pid>/environ`` is that environment as a file. Both print
what ``env`` prints. ``ps -e`` / ``-ef`` select every process and are not environment dumps.
``systemctl show`` and ``docker inspect`` / ``podman inspect`` print the environment a unit or container is
given, several assignments on one line or as a JSON array.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from agent.redaction.file_reads import read_in

# The process id may be looked up inline (``/proc/$(pgrep app)/environ``), which splits into several words.
_PROC_ENVIRON_RE = re.compile(r"(?<![\w./~}-])/proc/(?:\d+|(?:thread-)?self|\$(?:\w+|[!$])|\$\{[^}/]+\}|\$\([^()]*\)|`[^`]*`|\*)/environ(?![\w./-])")
# Another user's process is read through these; their short options that take a value.
_WRAPPER_VALUE_OPTIONS = {"sudo": "ughpCDRTUrt", "doas": "uC"}
# ``ps`` options that take a value: a column or user name (``-o user``) is no BSD flag letter.
_PS_VALUE_OPTIONS = "opuUCgGtOkq"
# These print a unit's or container's configured environment, given this verb.
_CONFIGURED_ENV_VERBS = {"systemctl": "show", "docker": "inspect", "podman": "inspect"}
# ``docker container inspect``: the kinds of object with an environment.
_INSPECTED_KINDS = ("container", "image", "service", "pod")
# A ``"NAME=value"`` element of a JSON array (no field: a ``:`` stands on neither side), and what precedes it.
_JSON_ENTRY_RE = re.compile(r'([\[,]\s*")([\w.-]+=(?:[^"\\]|\\.)*+)(?="\s*[,\]])')
# ``/proc/$(pgrep -f app | head -1)/environ``: the pipe splits the path over two pipeline segments.
_PIPED_LOOKUP_RE = re.compile(r"(?<![\w./~}-])/proc/(?:\$\([^()]*[|;&][^()]*\)|`[^`]*[|;&][^`]*`)/environ(?![\w./-])")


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


def _behind_sudo(tokens: list[str]) -> tuple[str, list[str]]:
    """The command ``tokens`` run and its arguments, past ``sudo`` / ``doas``, their options and assignments."""
    values = _WRAPPER_VALUE_OPTIONS.get(tokens[0].rsplit("/", 1)[-1])
    at = 0 if values is None else 1
    while values is not None and at < len(tokens) and (tokens[at].startswith("-") or "=" in tokens[at]):
        at += 2 if tokens[at][0] == "-" and _value_is_next_word(tokens[at], values) else 1
    return (tokens[at].rsplit("/", 1)[-1] if tokens[at:] else ""), tokens[at + 1:]


def prints_configured_environment(tokens: list[str]) -> bool:
    """True for ``systemctl show`` and ``docker`` / ``podman inspect``."""
    name, args = _behind_sudo(tokens)
    verb = _CONFIGURED_ENV_VERBS.get(name.removesuffix(".exe"))
    after_option = False
    for arg in args:
        if arg == verb:
            return True
        # Another verb ends the search; the word after an option may be its value (``--context prod``).
        if not (arg.startswith("-") or after_option or arg in _INSPECTED_KINDS):
            return False
        after_option = arg.startswith("-")
    return False


def redact_env_entries(output: str, redact: Callable[[str], str]) -> str:
    """*output* with *redact* applied to each ``"NAME=value"`` array element and to the text between them.

    The assignment pass reads a value up to the next space. In JSON that is past the closing quote, and in
    compact JSON past the rest of the document."""
    return "".join(map(redact, _JSON_ENTRY_RE.split(output)))


def prints_process_environment(segment: str, tokens: list[str]) -> bool:
    """True when ``segment`` (one command of a pipeline, ``tokens`` with quotes removed) prints a process's environment."""
    name, args = _behind_sudo(tokens)
    if name == "ps":
        return _ps_prints_environment(args)
    # A reader names the file among its operands; its pattern is not one (``grep /proc/self/environ notes.md``).
    read = read_in(segment)
    texts = [word.replace("'", "").replace('"', "") for word in read.operands] if read else [" ".join(tokens)]
    return any(_PROC_ENVIRON_RE.search(text) for text in texts)
