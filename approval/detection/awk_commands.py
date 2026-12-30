"""The shell commands an inline awk program spells out: ``system("cmd")`` and ``print | "cmd"``.

awk hands both to ``sh -c``. Only the command text is returned, so a program that pipes to ``"sort"`` is judged by
``sort`` and stays quiet. A command joined from several parts is read up to the end of its first string, with ``$x``
for the rest: ``"rm -rf /home/" $1`` is not a wipe of /home. ``"cmd" | getline`` is not read: the string in front of
the pipe can be the last part of a joined command, and a refusal over that part alone could not be approved.
"""

import re

from approval.detection import parser_budget as _parser_budget

# A string (one without an end runs to the end of the text, so the search never restarts inside it), a comment, or a
# regex where awk can only read one. A quote in the last two opens no string: `gsub(/"/, "")`.
_LITERAL_RE = re.compile(
    r'"((?:\\.|[^"\\])*+)(?:"|\\?\Z)|#[^\n]*|(?:\A|[(,~!={};&|\n])[ \t]*/(?:\\.|[^/\\\n])+/', re.DOTALL)
_SYSTEM_CALL_RE = re.compile(r"\bsystem\s*\([\s(]*\Z")
# Nothing follows the string, so it is the whole command.
_COMMAND_ENDS_RE = re.compile(r"[ \t]*(?:[;})\n#]|\Z)")
_ESCAPES = {"n": "\n", "t": "\t"}


def awk_shell_commands(args: list[str]) -> list[str]:
    """Literal shell commands in the awk program among *args* (a ``-f`` file is not read)."""
    commands = []
    for program in args:
        _parser_budget.charge(len(program))
        previous_end = 0
        for literal in _LITERAL_RE.finditer(program):
            before = program[previous_end:literal.start()]
            previous_end = literal.end()
            if literal.group(1) is None:
                continue
            piped = before.rstrip("( \t\n")
            piped_into = piped.endswith("|&") or (piped.endswith("|") and not piped.endswith("||"))
            if piped_into or _SYSTEM_CALL_RE.search(before):
                text = re.sub(r"\\(.)", lambda m: _ESCAPES.get(m[1], m[1]), literal.group(1), flags=re.DOTALL)
                commands.append(text if _COMMAND_ENDS_RE.match(program, literal.end()) else text + "$x")
    return commands
