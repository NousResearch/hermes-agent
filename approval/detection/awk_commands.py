"""The shell commands an inline awk program spells out: ``system("cmd")`` and ``print | "cmd"``.

awk hands both to ``sh -c``. Only the command text is returned, so a program that pipes to ``"sort"`` is judged by
``sort`` and stays quiet. A command joined from several parts is read up to the end of its first string, with ``$x``
for the rest: ``"rm -rf /home/" $1`` is not a wipe of /home. ``"cmd" | getline`` is not read: the string in front of
the pipe can be the last part of a joined command, and a refusal over that part alone could not be approved.
"""

import re

from approval.detection import parser_budget as _parser_budget

# A string or regex without an end runs to the end of the text or line, so the search never restarts inside it.
_TOKEN_RE = re.compile(
    r'(?P<blank>(?:[ \t\r]|\\\r?\n)++|#[^\n]*)|(?P<string>"(?:\\.|[^"\\])*+(?:"|\\?\Z))'
    r"|(?P<value>[A-Za-z_]\w*|[\d.]+)|\|[|&]|&&|\+\+|--|[=!<>]=|!~|.", re.DOTALL)
# Inside `[...]` a `/` does not end a regex, and a `]` in first place does not end the bracket.
_REGEX_RE = re.compile(
    r"/(?:\\.|\[\^?\]?(?:\\.|\[:\w*:\]|[^\]\\\n])*+(?:\]|(?=\n)|\Z)|[^/\\\n\[])*+(?:/|(?=\n)|\Z)", re.DOTALL)
_BEFORE_REGEX_WORDS = frozenset("case delete do else exit in print printf return".split())
_HEADER_WORDS = frozenset({"if", "while", "for"})
_COMMAND_ENDS = frozenset(";})\n")
# In front of one of these the string is compared, not run: `system("a" == $1 ? "b" : "c")`.
_COMPARISONS = frozenset("== != < <= > >= ~ !~ ? && || in".split())
_ESCAPE_RE = re.compile(r"\\(?:([0-7]{1,3})|(x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,8})|(\r?\n)|(.))", re.DOTALL)
_ESCAPES = dict(zip("abfnrtv", "\a\b\f\n\r\t\v"))

# The common options of gawk, mawk, nawk and busybox; `d D L o p` take an attached value only. Any other one, such as
# `-W` or `-safe`, makes awk_programs return the rest.
_SHORT_OPTIONS_RE = re.compile(r"-[bcCghIkMnNOPrsStV]*(?:([eEfFilv])(.*)|[dDLop].*)?", re.DOTALL)
_LONG_OPTIONS_WITH_ARG = {"assign": "v", "exec": "E", "field-separator": "F", "file": "f", "include": "i", "load": "l",
                          "source": "e"}


def awk_programs(args: list[str], expansions: set[int]) -> list[str]:
    """The program texts among *args*: each ``-e`` value, else the first operand unless ``-f`` names a file. Every
    argument is returned from an unknown option on, or from one whose index is in *expansions*: ``"${opts[@]}"`` can
    be options, the program or nothing."""
    programs, index, in_options, has_program = [], 0, True, False
    while index < len(args):
        word, index = args[index], index + 1
        if index - 1 in expansions:
            return programs + args[index - 1:]
        if not in_options or word == "-" or not word.startswith("-"):
            return programs if has_program else [*programs, word]
        if word == "--":
            in_options = False
            continue
        if word.startswith("--"):
            name, attached, value = word[2:].partition("=")  # a unique start of the name is enough
            option = next((short for long, short in _LONG_OPTIONS_WITH_ARG.items() if long.startswith(name)), None)
        elif match := _SHORT_OPTIONS_RE.fullmatch(word):
            option, value = match.groups()
            attached = value
        else:
            return programs + args[index - 1:]
        if option and not attached:
            value, index = "".join(args[index:index + 1]), index + 1
        if option == "e":
            programs.append(value)
        if option == "E":
            break
        has_program = has_program or option in ("e", "f")
    return programs


def _unescape(match: re.Match) -> str:
    octal, hexadecimal, newline, char = match.groups()
    if newline:
        return ""
    if char:
        return _ESCAPES.get(char, char)
    return chr(int(octal, 8) & 0xFF if octal else min(int(hexadecimal[1:], 16), 0x10FFFF))


def awk_shell_commands(programs: list[str]) -> list[str]:
    """Literal shell commands in *programs*, awk program texts."""
    commands = []
    for program in programs:
        _parser_budget.charge(len(program))
        position, previous, headers = 0, "", []
        after_value = runs_next = False  # whether a `/` divides, and whether a string here is a command
        command = None  # the last one, until the token behind it shows whether it is whole
        while token := (None if after_value else _REGEX_RE.match(program, position)) or _TOKEN_RE.match(program, position):
            text, position = token[0], token.end()
            if token.lastgroup == "blank":
                continue
            if command is not None and text not in _COMPARISONS:
                commands.append(command if text in _COMMAND_ENDS else command + "$x")
            command = _ESCAPE_RE.sub(_unescape, text[1:].removesuffix('"')) if runs_next and text[0] == '"' else None
            if text == "(":
                headers.append(previous in _HEADER_WORDS)
            else:
                runs_next = text in ("system", "|", "|&")
            if text == ")":
                after_value = not (headers and headers.pop())  # `if (x) /re/`
            elif text not in ("++", "--"):
                after_value = bool(token.lastgroup and text not in _BEFORE_REGEX_WORDS) or text == "]" or (
                    len(text) > 1 and text[0] == "/")
            previous = text
        if command is not None:
            commands.append(command)
    return commands
