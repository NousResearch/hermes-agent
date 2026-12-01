"""Quoted data that only mentions a gated command is not that command (#87973).

The ``git clean -f`` and ``hermes update`` rules match their text anywhere, so a commit message or an
``echo`` that merely names the command (``git commit -m "use git clean -fdx"``) asked for approval.
Anchoring the rules to command position would lose the carriers that run a later word as a command
(``ssh host git clean -fdx``, ``xargs``, ``watch``, ``timeout``, ``git submodule foreach``), so the raw
match stands unless the text sits only inside quotes AND every command in the line is one that never
executes its arguments. Anything else (a shell, a launcher, an assignment, a substitution, a redirect)
keeps the approval prompt.
"""

import os
import re

from tools.approval_parser_budget import _scan_shell

_QUOTED_DATA_RULES = frozenset({
    "git clean with force (deletes untracked files)",
    "hermes update (restarts gateway, kills running agents)",
})
# Commands whose arguments are data. Options that take a program are excluded by leaving the command
# out (rg --pre, ag --pager) or by allowing only subcommands without one (git clone/fetch/pull/push take
# --upload-pack/--receive-pack, git grep takes -O<pager>). printf stays out: `printf -v 'a[$(cmd)]'`
# evaluates the array subscript, so a quoted substitution there runs (and `-v` may itself be quoted).
_DATA_COMMANDS = frozenset({"echo", "grep", "egrep", "fgrep", "cd", "true"})
_DATA_SUBCOMMANDS = {
    "git": frozenset({"add", "commit", "tag", "log", "show", "notes", "status", "diff", "stash", "branch",
                      "switch", "checkout", "restore"}),
    "gh": frozenset({"pr", "issue", "search"}),
}
# Text that can turn quoted data into a command or a script: substitutions, process substitution,
# redirections and heredocs (`echo 'hermes update' >> ~/.profile`).
_EXECUTABLE_HINTS = ("$(", "`", "<", ">")


# Every unquoted separator or group character of the masked line starts a command. Over-splitting
# (an escaped `\;`, a `{` inside a word) only adds commands that must pass the check, never hides one.
_COMMAND_START = re.compile(r'[;&|\n(){}]')
# The first two words of a command. A quoted command word masks to its bare quote characters and an
# escaped one keeps its backslash, so neither names a data command.
_LEADING_WORDS = re.compile(r'\s*+(\S*+)\s*+(\S*+)')


def _mask_quoted_prose(command: str) -> str:
    """Blank out quoted string CONTENT for positionless hardline matching (detection-only).
    Quote characters stay; inside double quotes `$(...)` and backtick spans are kept RAW because
    the shell really executes them. An unclosed quote masks to end-of-string, which cannot hide a
    runnable command (the shell would not run it either).

    Detection-only rewrite used by the quote-masked hardline rules (redirect-to-block-device, fork bomb):
    text inside single or double quotes is data the shell passes as an argument, so `echo "cat f >
    /dev/sda"` must not trip the unconditional floor (#93392). Unquoted text is untouched.
    """
    return "".join(
        command[i:j] if quote is None or kind in ("quote", "subst") else " " * (j - i)
        for kind, i, j, quote in _scan_shell(command, subst="q", naive_backtick=True)
    )


def _is_data_command(command: str) -> bool:
    name, subcommand = _LEADING_WORDS.match(command).groups()
    name = os.path.basename(name.lower())
    if not name or name in _DATA_COMMANDS:
        return True
    return subcommand.lower() in _DATA_SUBCOMMANDS.get(name, ())


def is_quoted_data_mention(description: str, variant: str, pattern_re) -> bool:
    """Whether a *description* rule matched *variant* only through quoted data no command executes."""
    if description not in _QUOTED_DATA_RULES:
        return False
    masked = _mask_quoted_prose(variant)
    if any(hint in masked for hint in _EXECUTABLE_HINTS) or pattern_re.search(masked):
        return False
    return all(_is_data_command(command) for command in _COMMAND_START.split(masked))
