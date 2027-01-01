"""Quoted text that a print or search command only shows is not a command (#87973).

The dangerous-command rules match their words anywhere in the line, on purpose: ``ssh host "rm -rf x"`` and
``xargs`` run text that sits in an argument. So a commit message, a search pattern or an ``echo`` that merely
names such a command asked for approval as well.

:func:`mask_inert_text` hides the quoted text only when the WHOLE line is provably harmless around it. Every
command must be on the closed list below, and the line may hold nothing the shell expands, substitutes, groups
or reads from: plain words, quotes, ``&&`` ``||`` ``;`` ``|`` and newlines, and output to ``/dev/null`` or a
plain text file. Anything else (a shell, ``xargs``, ``$(``, a backtick, a heredoc, an assignment, ``&``, an
unknown character) leaves the line untouched, so the rules see what they saw before. Unquoted words, quoted
words without whitespace (``"-rf"``) and redirect targets are never hidden.

This reads quotes as bash, zsh and sh do, so :func:`only_names_command` applies it only where one of them reads
the line first. An SSH host's login shell may be fish or PowerShell, and ``!cmd`` on Windows runs in ``cmd.exe``.
"""

import os
import re

from approval.detection.patterns import detect_dangerous_command, disk_wipe, hardline_scan_incomplete
from approval.detection.variation_selectors import _HIDDEN_VARIATION_SELECTOR_RE

# Commands that print or search their arguments and have no option that runs one. ``printf`` is not here:
# ``printf -v 'a[$(cmd)]'`` evaluates the subscript.
_TEXT_COMMANDS = frozenset({"cat", "cd", "echo", "egrep", "fgrep", "grep", "head", "ls", "pwd", "rg", "tail", "true", "wc"})
# Same for these subcommands. ``git grep -O<pager>``, ``git push --receive-pack`` and the like stay out.
_TEXT_SUBCOMMANDS = {
    "git": frozenset({"add", "commit", "diff", "log", "show", "status", "tag"}),
    "gh": frozenset({"issue", "pr", "search"}),
}
# Options that do run a program (``rg --pre``) or write a file (``git log --output``), abbreviations included.
_ACTIVE_OPTIONS = {"rg": ("--pre", "--hostname-bin"), "git": ("--ou",)}

_QUOTED = r"""'[^']*'|"(?:[^"\\$`]|\\.)*\""""
_PLAIN = r"[\w./:@%+=,~^-]"
_TOKEN_RE = re.compile(
    rf"""(?P<space>[ \t]+)
      | (?P<end>&&|\|\||[;|\n])
      | (?P<redirect>[12]?>&[12](?=[ \t;|\n&]|$) | [12]?>>?[ \t]*(?P<target>{_PLAIN}+)(?=[ \t;|\n&]|$))
      | (?P<word>(?:{_QUOTED}|{_PLAIN}[*?]*)+)""",
    re.VERBOSE | re.DOTALL | re.ASCII)
_QUOTED_RE = re.compile(_QUOTED, re.DOTALL)
# A file no program runs by itself. ``CMakeLists.txt`` is a build script.
_TEXT_FILE_RE = re.compile(r"/dev/null|(?!(?:.*/)?cmakelists\.txt$).*[^/]\.(?:csv|log|md|rst|txt)", re.IGNORECASE)


def _is_text_command(words: list[str]) -> bool:
    """Whether the command made of the raw *words* only prints or searches. Its name must be unquoted."""
    name = words[0]
    if name not in _TEXT_COMMANDS and (len(words) < 2 or words[1] not in _TEXT_SUBCOMMANDS.get(name, ())):
        return False
    active = _ACTIVE_OPTIONS.get(name)
    return active is None or not any(re.sub(r"""['"\\]""", "", word).startswith(active) for word in words)


def _hide(quoted: re.Match[str]) -> str:
    text = quoted.group()
    return f"{text[0]}{'x' * (len(text) - 2)}{text[0]}" if re.search(r"\s", text) else text


def mask_inert_text(command: str) -> str:
    """*command* with the quoted text of a pure print/search line hidden (same length), else unchanged."""
    if not ("'" in command or '"' in command) or not all(ch.isprintable() or ch in "\n\t" for ch in command):
        return command
    if _HIDDEN_VARIATION_SELECTOR_RE.search(command):  # hidden characters are a finding of their own
        return command
    pieces: list[str] = []
    words: list[str] = []
    pos = 0
    while pos < len(command):
        token = _TOKEN_RE.match(command, pos)
        if token is None:
            return command
        text, pos = token.group(), token.end()
        if token["word"]:
            words.append(text)
            text = _QUOTED_RE.sub(_hide, text)
        elif token["target"] and not _TEXT_FILE_RE.fullmatch(token["target"]):
            return command
        elif token["end"] and words:
            if not _is_text_command(words):
                return command
            words = []
        pieces.append(text)
    return "".join(pieces) if not words or _is_text_command(words) else command


def only_names_command(command: str, env_type: str) -> bool:
    """Whether a *command* flagged as dangerous only names the dangerous part, in text nothing runs. Never for a
    command read as erasing a disk: a person answers for each of those."""
    if env_type != "local" or os.name == "nt" or hardline_scan_incomplete(command) or disk_wipe(command):
        return False
    masked = mask_inert_text(command)
    return masked != command and not detect_dangerous_command(masked)[0]
