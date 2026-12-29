"""Masks the ``NAME => value`` environment lines ``launchctl print``, ``procinfo`` and ``dumpstate`` write.

A launchd job's environment often holds its API keys. ``=>`` also appears in Perl, PHP and Ruby source,
so the pass runs only for output of those commands.
"""

import re

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

_COMMAND_BREAKS = frozenset("\n;|&()`")
# ``procinfo`` and ``dumpstate`` list environments in the same form as ``print``.
_LISTING_SUBCOMMANDS = (["print"], ["procinfo"], ["dumpstate"])
# Words a shell allows in front of the command it runs.
_PREFIX_WORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{", "time", "command", "exec",
                           "builtin", "sudo"})
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_]\w*\+?=")
# sudo options whose argument is the next word.
_SUDO_ARGUMENT_OPTIONS = frozenset("CDRTUghprtu")
_SUDO_LONG_ARGUMENT_OPTIONS = frozenset({
    "--chdir", "--chroot", "--close-from", "--command-timeout", "--group", "--host", "--other-user", "--prompt",
    "--role", "--type", "--user"})
# The line-number gutter of ``grep -n`` and ``cat -n`` stays in front of the name.
_ENV_LINE_RE = re.compile(
    rf"^([ \t]*+{_LINE_NUMBER_GUTTER})([A-Za-z_]\w{{0,100}}+)([ \t]*+=>[ \t]*+)(\S.*)$", re.MULTILINE)


def _simple_commands(command: str) -> list[list[str]]:
    """The words of each simple command, quotes removed.

    Quoted text stays one word, so a file name or pattern that merely contains the command never matches.
    A ``$(`` or backtick inside double quotes starts a command of its own, as it does in a shell."""
    commands: list[list[str]] = [[]]
    word: str | None = None
    nested: list[str] = []  # '"' inside double quotes; ")" or "`" inside a substitution opened there
    i = 0
    while i < len(command):
        ch = command[i]
        i += 1
        if nested and nested[-1] == '"':
            if ch == '"':
                nested.pop()
                continue
            if ch != "`" and command[i - 1:i + 1] != "$(":
                word = (word or "") + ch
                continue
            nested.append(")" if ch == "$" else "`")
            i += ch == "$"
        elif ch == "'":
            end = command.find("'", i)
            end = len(command) if end < 0 else end
            word = (word or "") + command[i:end]
            i = end + 1
            continue
        elif ch == '"':
            nested.append('"')
            word = word or ""
            continue
        elif ch == "#" and word is None:  # a comment ends at the newline, whatever quotes it holds
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
            continue
        elif ch not in _COMMAND_BREAKS and not ch.isspace():
            word = (word or "") + ch
            continue
        elif nested and ch == nested[-1]:
            nested.pop()
        if word is not None:
            commands[-1].append(word)
            word = None
        if not ch.isspace() or ch == "\n":
            commands.append([])
    if word is not None:
        commands[-1].append(word)
    return commands


def _lists_launchd_env(words: list[str]) -> bool:
    i = 0
    sudo = False
    while i < len(words):
        word = words[i]
        if word.startswith("-"):  # an option of sudo, time, command or exec
            takes_argument = word in _SUDO_LONG_ARGUMENT_OPTIONS or (
                not word.startswith("--") and word[-1] in _SUDO_ARGUMENT_OPTIONS)
            i += sudo and takes_argument
        elif word not in _PREFIX_WORDS and not _ASSIGNMENT_RE.match(word):
            break
        sudo = sudo or word == "sudo"
        i += 1
    return words[i:i + 1] in (["launchctl"], ["/bin/launchctl"]) and words[i + 1:i + 2] in _LISTING_SUBCOMMANDS


def redact_launchd_env(output: str, command: str | None, mask, should_redact_assignment) -> str:
    """Mask the value (the rest of the line) of each variable whose name marks a credential.

    The policy helpers are agent.redact's own, passed in so this module never imports the facade back."""
    if "=>" not in output or not isinstance(command, str) or "launchctl" not in command:
        return output
    if not any(_lists_launchd_env(words) for words in _simple_commands(command)):
        return output

    def _sub(m: "re.Match[str]") -> str:
        indent, name, arrow, value = m.groups()
        if not should_redact_assignment(name, value, check_keyword=True):
            return m.group(0)
        return f"{indent}{name}{arrow}{mask(value)}"

    return _ENV_LINE_RE.sub(_sub, output)
