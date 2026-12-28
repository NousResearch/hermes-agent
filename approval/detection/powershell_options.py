"""PowerShell's own command-line options, for the "PowerShell encoded command execution" approval rule.

:mod:`approval.detection.patterns` appends ``_PS_ENCODED_COMMAND_SWITCH`` to the program name.
"""


def _ps_prefixes(*names: tuple[str, int]) -> str:
    """Every prefix PowerShell accepts of each (option name, shortest accepted length), longest first."""
    return "|".join(name[:n] for name, least in names for n in range(len(name), least - 1, -1))


# PowerShell reads every prefix of -EncodedCommand (-e, -en, -enc, -enco, ...) and the -ec alias as
# that switch; -EncodedArguments (-encodeda..., -ea) is not one of them. `-e`, `-enc` and the full
# name match anywhere after the program, as they always have. The other spellings count only among
# PowerShell's own options, which end at the first word that is not an option or an option's value
# (PowerShell runs it as the script: `pwsh build.ps1 -En utf8`), at -File, -Command (any prefix) or
# -CommandWithArgs and at a shell separator; `-En` after that is the script's `-Encoding`. A listed
# value option takes the next word whatever it looks like (`-CustomPipeName -c -ec ...`); an option
# that is not listed may take one. Up to 8 redirections in a row and words that are only an expansion
# (`"$@"`, `$env:OPTS`, `@opts`, `%OPTS%`) are stepped over.
# 64 options in a row raise the rule by themselves: every `pwsh` on the line starts a walk of its own,
# so a walk needs a bound, and no real command line comes near this one.
_PS_SCRIPT_FOLLOWS = "cwa|" + _ps_prefixes(("file", 1), ("commandwithargs", 1))
_PS_NO_VALUE_SWITCH = "sta|mta|" + _ps_prefixes(
    ("noprofile", 3), ("nologo", 3), ("noninteractive", 4), ("noexit", 3), ("login", 1), ("interactive", 1), ("noprofileloadtime", 17))
_PS_VALUE_OPTION = "ep|wd|if|of|ea|" + _ps_prefixes(
    ("executionpolicy", 2), ("workingdirectory", 2), ("windowstyle", 1), ("inputformat", 3), ("outputformat", 1),
    ("configurationname", 6), ("configurationfile", 17), ("custompipename", 3), ("settingsfile", 8), ("encodedarguments", 8))
_PS_DASH, _PS_NAME_END = r"[\"']?(?:--?|/)[\"']?", r"[\"']?(?!\S)"
_PS_ENCODED_COMMAND_SPELLINGS = r"[\"']?-[\"']?(?:ec|" + _ps_prefixes(("encodedcommand", 1)) + r")\b"
_PS_EXPANSION = r"(?:\$?\((?:[^()\n]++|\([^()\n]*\))*+\)|`[^`\n]*`)"  # $(...), nested once, or backticks
_PS_WORD = r"(?:" + _PS_EXPANSION + r"""|"[^"\n]*"|'[^'\n]*'|[^\s;&|<>()`"'])++"""
# PowerShell continues a line with a trailing ` after white space, cmd with a trailing ^; the ` that closes V=`pwsh -v` does not.
_PS_BLANK = r"(?:[^\S\n]|(?:(?<=\s)`|\^)\r?\n)"
_PS_GAP = _PS_BLANK + r"++(?:(?:\d*|&)[<>]++&?[^\S\n]*+(?:" + _PS_WORD + r")?" + _PS_BLANK + r"++){0,8}+"  # blanks and redirections
_PS_OPTION_STEP = (
    r"(?:" + _PS_GAP + r"(?:" + _PS_DASH + r"(?:" + _PS_NO_VALUE_SWITCH + r")" + _PS_NAME_END +
    r"|" + _PS_DASH + r"(?:" + _PS_VALUE_OPTION + r")" + _PS_NAME_END + _PS_GAP
    # An empty value (`-config ""`) is gone by the time the rule runs: the next option is not the value.
    + r"(?!" + _PS_ENCODED_COMMAND_SPELLINGS + r"|" + _PS_DASH + r"(?:" + _PS_VALUE_OPTION + r")" + _PS_NAME_END + r")" + _PS_WORD +
    r"|(?=[\"']?-)(?!" + _PS_DASH + r"(?:" + _PS_SCRIPT_FOLLOWS + r")" + _PS_NAME_END + r")(?!" + _PS_ENCODED_COMMAND_SPELLINGS + r")"
    + _PS_WORD + r"(?:" + _PS_GAP + r"(?![\"']?-)" + _PS_WORD + r")?"
    r"|[\"']?(?:\$[\w:]+|\$[@*]|\$\{[^}\s]*\}|@\w+|%(?:\w+%|\*)|" + _PS_EXPANSION + r")++" + _PS_NAME_END + r"))")
_PS_ENCODED_COMMAND_SWITCH = (
    r"(?:.*\s-(?:encodedcommand|enc|e)\b"
    # The rest of the program word: pwsh-preview.cmd, $(which pwsh 2>/dev/null), (Get-Command pwsh).Source
    r"|(?:-preview|-lts)?(?:\.(?:exe|cmd|dll))?(?:\s*2>\s*/dev/null(?=[)`]))?[)`\"']*+(?:\.(?:source|path)\b)?"
    r"(?:" + _PS_OPTION_STEP + r"{64}+|" + _PS_OPTION_STEP + r"*+" + _PS_GAP + _PS_ENCODED_COMMAND_SPELLINGS + r"))")
