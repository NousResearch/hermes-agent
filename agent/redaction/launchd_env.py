"""Masks the ``NAME => value`` environment lines ``launchctl print``, ``procinfo`` and ``dumpstate`` write.

A launchd job's environment often holds its API keys. ``=>`` also appears in Perl, PHP and Ruby source,
so the pass runs only for output of those commands.
"""

import re

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

_COMMAND_BREAKS = frozenset("\n;|&)")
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
    ``$( )``, backticks and ``( )`` hold commands of their own; the command around them goes on after them."""
    current: list[str] = []
    commands = [current]
    word: str | None = None
    quoted = False  # inside double quotes
    outer: list[tuple[list[str], str | None, bool, str]] = []  # what each open substitution interrupted, and its closer
    i = 0
    while i < len(command):
        ch = command[i]
        i += 1
        if not quoted and outer and ch == outer[-1][3]:
            if word is not None:
                current.append(word)
            current, word, quoted, _ = outer.pop()
            word = (word or "") + "$"  # stands for what the substitution printed
        elif ch == "`" or (command[i - 1:i + 1] == "$(" if quoted else ch == "("):
            outer.append((current, word, quoted, "`" if ch == "`" else ")"))
            current, word, quoted = [], None, False
            commands.append(current)
            i += ch == "$"
        elif quoted:
            quoted = ch != '"'
            word = (word or "") + ch * quoted
        elif ch == "'":
            end = command.find("'", i)
            end = len(command) if end < 0 else end
            word = (word or "") + command[i:end]
            i = end + 1
        elif ch == '"':
            quoted = True
            word = word or ""
        elif ch == "#" and word is None:  # a comment ends at the newline, whatever quotes it holds
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
        elif ch not in _COMMAND_BREAKS and not ch.isspace():
            word = (word or "") + ch
        else:
            if word is not None:
                current.append(word)
                word = None
            if ch in _COMMAND_BREAKS:
                current = []
                commands.append(current)
    if word is not None:
        current.append(word)
    return commands


def _lists_launchd_env(words: list[str]) -> bool:
    i = 0
    sudo = False
    while i < len(words):
        word = words[i]
        if sudo and word.startswith("-"):
            i += word in _SUDO_LONG_ARGUMENT_OPTIONS or (
                not word.startswith("--") and word[-1] in _SUDO_ARGUMENT_OPTIONS)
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
