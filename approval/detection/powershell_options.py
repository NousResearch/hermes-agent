"""PowerShell's own command-line options, for the "PowerShell encoded command execution" approval rule.

:mod:`approval.detection.patterns` appends ``_PS_ENCODED_COMMAND_SWITCH`` to the program name.
"""


def _ps_prefixes(*names: tuple[str, int]) -> str:
    """Every prefix PowerShell accepts of each (option name, shortest accepted length), longest first."""
    return "|".join(name[:n] for name, least in names for n in range(len(name), least - 1, -1))


def _ps_brackets(levels: int) -> str:
    """``(...)`` or ``{...}`` holding up to *levels* - 1 more inside; a bracket in quotes does not count."""
    inner = _ps_brackets(levels - 1) if levels > 1 else r"(?!)"
    return r"[({](?:[^(){}\"'\n]++|" + _ps_double_quoted(inner) + r"|'[^'\n]*'|[\"']|" + inner + r")*+[)}]"


def _ps_double_quoted(brackets: str) -> str:
    """One double-quoted string; the quotes of a substitution inside it do not end it."""
    return r'"(?:[^"$`\n]++|\$' + brackets + r'|`[^`\n]*`|[$`])*+"'


# PowerShell reads every prefix of -EncodedCommand (-e, -en, -enc, -enco, ...) and the -ec alias as
# that switch; -EncodedArguments (-encodeda..., -ea) is not one of them. `-e`, `-enc` and the full
# name match anywhere after the program, as they always have. The other spellings count only among
# PowerShell's own options, which end at the first word that is not an option or an option's value
# (PowerShell runs it as the script: `pwsh build.ps1 -En utf8`), at -File, -Command (any prefix) or
# -CommandWithArgs and at a shell separator; `-En` after that is the script's `-Encoding`. A listed
# value option takes the next word whatever it looks like (`-CustomPipeName -c -ec ...`); an option
# that is not listed may take one. Up to 8 redirections in a row and words that are only an expansion
# (`"$@"`, `$env:OPTS`, `@opts`, `%OPTS%`) are stepped over. A word may hold substitutions three levels deep.
# 64 options in a row raise the rule by themselves: every `pwsh` on the line starts a walk of its own,
# so a walk needs a bound, and no real command line comes near this one.
_PS_SCRIPT_FOLLOWS = "cwa|" + _ps_prefixes(("file", 1), ("commandwithargs", 1))
_PS_NO_VALUE_SWITCH = "sta|mta|" + _ps_prefixes(
    ("noprofile", 3), ("nologo", 3), ("noninteractive", 4), ("noexit", 3), ("login", 1), ("interactive", 1), ("noprofileloadtime", 17))
_PS_VALUE_OPTION = "ep|wd|if|of|ea|" + _ps_prefixes(
    ("executionpolicy", 2), ("workingdirectory", 2), ("windowstyle", 1), ("inputformat", 3), ("outputformat", 1),
    ("configurationname", 6), ("configurationfile", 17), ("custompipename", 3), ("settingsfile", 8), ("encodedarguments", 8))
_PS_DASH, _PS_NAME_END = r"[\"']?(?:--?|/)[\"']?", r"[\"']?(?![^\s<>&])"
_PS_ENCODED_COMMAND_SPELLINGS = r"[\"']?-[\"']?(?:ec|" + _ps_prefixes(("encodedcommand", 1)) + r")\b"
_PS_EXPANSION = r"(?:(?:(?=\()|\$)" + _ps_brackets(3) + r"|`[^`\n]*`)"  # $(...), (...), ${...}, `...`
_PS_WORD = r"(?:" + _PS_EXPANSION + r"|" + _ps_double_quoted(_ps_brackets(3)) + r"""|'[^'\n]*'|[^\s;&|<>()`"'])++"""
# PowerShell continues a line with a trailing ` after white space, cmd with a trailing ^; the ` that closes V=`pwsh -v` does not.
_PS_BLANK = r"(?:[^\S\n]|(?:(?<=\s)`|\^)\r?\n)"
# Blanks and redirections; a redirection may follow the word before it without a blank (`-nop>out.txt`).
_PS_WORD_END = r"(?:" + _PS_BLANK + r"++|(?=&?[<>]))"
_PS_GAP = _PS_WORD_END + r"(?:(?:\d*|&)[<>]++&?[^\S\n]*+(?:" + _PS_WORD + r")?" + _PS_WORD_END + r"){0,8}+"
_PS_OPTION_STEP = (
    r"(?:" + _PS_GAP + r"(?:" + _PS_DASH + r"(?:" + _PS_NO_VALUE_SWITCH + r")" + _PS_NAME_END +
    r"|" + _PS_DASH + r"(?:" + _PS_VALUE_OPTION + r")" + _PS_NAME_END + _PS_GAP
    # An empty value (`-config ""`) is gone by the time the rule runs: the next option is not the value.
    + r"(?!" + _PS_ENCODED_COMMAND_SPELLINGS + r"|" + _PS_DASH + r"(?:" + _PS_VALUE_OPTION + r")" + _PS_NAME_END + r")" + _PS_WORD +
    r"|(?=[\"']?-)(?!" + _PS_DASH + r"(?:" + _PS_SCRIPT_FOLLOWS + r")" + _PS_NAME_END + r")(?!" + _PS_ENCODED_COMMAND_SPELLINGS + r")"
    + _PS_WORD + r"(?:" + _PS_GAP + r"(?![\"']?-)" + _PS_WORD + r")?"
    r"|[\"']?(?:\$[\w:]+|\$[@*]|@\w+|%(?:\w+%|\*)|" + _PS_EXPANSION + r")++" + _PS_NAME_END + r"))")
_PS_ENCODED_COMMAND_SWITCH = (
    r"(?:.*\s-(?:encodedcommand|enc|e)\b"
    # The rest of the program word: pwsh-preview.cmd, $(which pwsh 2>/dev/null | head -1), (Get-Command pwsh).Source
    # (a pipe or `||` counts only up to the bracket that closes around the program: `which pwsh || ./setup.sh $(pwd) -en x` has none)
    r"|(?:-preview|-lts)?(?:\.(?:exe|cmd|bat|com|dll))?(?:(?:\s*2>(?:\s*/dev/null|&1))?"
    r"(?:\s*(?:\|\|?|&&)(?:[^()`\n]++|\([^()`\n]*\))*+)?(?=[)`]))?"
    r"[)`\"']*+(?:\.(?:source|path|definition)\b)?"
    r"(?:" + _PS_OPTION_STEP + r"{64}+|" + _PS_OPTION_STEP + r"*+" + _PS_GAP + _PS_ENCODED_COMMAND_SPELLINGS + r"))")
