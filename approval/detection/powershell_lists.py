"""A PowerShell delete next to a list whose joined paths fall apart (#147373).

PowerShell's comma binds tighter than ``+``: ``'a', $env:X + '\b'`` is the list ``a``, ``$env:X``, ``\b``, so a delete
over it removes all of ``$env:X``. ``('a', ($env:X + '\b'))`` is one path per item. A reviewer model reads the first as
the second, so the description is in ``SMART_MANUAL_ONLY_DESCRIPTIONS``: a person decides, one command at a time.
"""

import re
from dataclasses import dataclass

from approval.detection.powershell_options import _PS_NO_VALUE_SWITCH, _PS_VALUE_OPTION, _ps_prefixes
from approval.detection.shell_heredoc import _scan_heredoc_command_unit, iter_heredoc_bodies, mask_heredoc_bodies_for_shell_scan

PS_SPLIT_LIST_DELETE_DESCRIPTION = "PowerShell delete over a list that splits joined paths into their parent folders"

_DELETE_VERB_RE = re.compile(r"(?i)(?<![\w-])(?:remove-item|rmdir|erase|del|rd|ri|rm)(?![\w-])")
# The word reader keeps the newline of a continued line. `@pwsh` is a makefile's or a batch file's, `$PWSH` a variable.
_POWERSHELL_WORD_RE = re.compile(r"(?i)(?:^[@$]?|[\\/\n])(?:powershell|pwsh)(?:\.exe)?$")
# `-File x.ps1 ...` or `x.ps1 ...` after PowerShell's own options: what follows are that script's arguments, not code.
_FILE_OPTION_RE = re.compile(
    rf"(?i)(?:\s*[-/]{{1,2}}(?:(?:{_PS_NO_VALUE_SWITCH})(?=\s)|(?:{_PS_VALUE_OPTION})\s+\S+))*+"
    rf"\s*(?:[-/]{{1,2}}(?:{_ps_prefixes(('file', 1))})\s|[^\s-]\S*\.ps1\s[^;|&\n]*\Z)")
_SUBSTITUTED_HEREDOC_RE = re.compile(r"\$\(\s*cat\s*<<[^\n]*\n")
# PowerShell tokens. An unclosed comment or here-string runs to the end, as in PowerShell. The shell may have left the
# backslash of `\$` and "\`" in place.
_TOKEN_RE = re.compile(r"""
    (?P<string>@'[^\S\n]*\n(?s:.*?)(?:\n'@|\Z) | @"[^\S\n]*\n(?s:.*?)(?:\n"@|\Z)
        | '[^']*+(?:''[^']*+)*' | "(?:[^"`]++|`(?s:.)|"")*")
    | (?P<blank>[^\S\n]+ | \\?`\r?\n | <\#(?s:.*?)(?:\#>|\Z) | (?<![^\s(){},;|&])\#[^\n]*)
    | (?P<variable>\\?\$(?:\{[^}\n]{1,100}\}|[\w:?^$]+))
    | (?P<open>(?P<call>(?:\??\.|::)\w+|(?i:new-object[^\S\n]+(?:-typename[^\S\n]+)?[\w.]+[^\S\n]*(?:-argumentlist[^\S\n]+)?))?(?:\\?\$|@)?[(\[{])
    | (?P<close>[)\]}])
    | (?P<member>(?:\??\.|::)\w*)
    | (?P<comma>,)
    | (?P<plus>\+(?![+=]))
    | (?P<operator>(?i:-(?:[ic]?(?:replace|split)|f))(?![\w-]))
    | (?P<end>[;|&\n])
    | (?P<word>[\w\\/*%~-]+|`?(?s:.))""", re.VERBOSE)
_NO_ITEM, _ITEM_EXPECTED, _IN_ITEM, _AFTER_ITEM = range(4)


@dataclass(slots=True)
class _Bracket:
    """What is known about the innermost open bracket (or the top level) of a script."""
    opener: str = ""
    arguments: bool = False  # a method call or an index: its commas build no list
    operands: bool = False  # after -f, -replace or -split: neither do these, up to the end of the statement
    item: int = _NO_ITEM  # where the item after the last list comma stands

    def read(self, kind: str) -> None:
        """Move on by one token that opens or closes no bracket."""
        if kind == "blank" or (kind == "end" and self.item == _ITEM_EXPECTED):  # a list goes on after `,` and a newline
            self.item = _AFTER_ITEM if self.item == _IN_ITEM else self.item
            return
        if kind == "end":
            self.operands = False
        elif kind == "operator":
            self.operands = True
        if kind == "comma":
            self.item = _NO_ITEM if self.arguments or self.operands else _ITEM_EXPECTED
        elif self.item != _IN_ITEM or kind not in ("string", "variable", "member"):
            self.item = _IN_ITEM if self.item == _ITEM_EXPECTED and kind in ("string", "variable") else _NO_ITEM


def deletes_over_split_list(script: str) -> bool:
    """Whether *script*, the text PowerShell runs, has both a delete and such a list. Commas in a method call
    (``$s.Replace('a', $b + 'c')``) build no list; those in a cmdlet's brackets (``rm('a', $b + 'c')``) do."""
    if not _DELETE_VERB_RE.search(script):
        return False
    brackets, previous = [_Bracket()], ""
    for token in _TOKEN_RE.finditer(script):
        kind, text, current = token.lastgroup or "word", token[0], brackets[-1]
        if kind == "operator" and previous == "word" and text in ("-f", "-F"):
            kind = "word"  # `rm -r -f a, b`: a flag, there is no value in front of it to format
        previous = previous if kind == "blank" else kind
        if kind == "plus" and current.item in (_IN_ITEM, _AFTER_ITEM):
            return True
        if kind == "open":
            in_item = text[-1] != "{" and current.item in (_ITEM_EXPECTED, _IN_ITEM)
            current.item = _IN_ITEM if in_item else _NO_ITEM
            brackets.append(_Bracket(text[-1], arguments=text[-1] == "[" or (text[-1] == "(" and token["call"] is not None)))
            continue
        # A `[` in a bare path (`C:\a[1`) opens nothing: it does not outlive its statement or the bracket around it.
        while text in (")", "}", ";", "\n") and brackets[-1].opener == "[":
            brackets.pop()
        if kind != "close":
            brackets[-1].read(kind)
        elif brackets[-1].opener + text in ("()", "[]", "{}"):
            brackets.pop()
    return False


def _powershell_scripts(command: str):
    """The script text of each command whose own command word is powershell/pwsh, also by a quoted or backslash path:
    its arguments without the shell's quoting, and what a heredoc or an ``echo`` pipes into it. Each is read to its own
    end: an ``rm`` or an awk list in a later command is not its script. One started by a launcher (``cmd /c``,
    ``ssh host``) is an argument there and keeps the general rules."""
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans, _shell_command_segment, _shell_segment_tokens)

    def is_powershell(word: str) -> bool:
        return any(map(_POWERSHELL_WORD_RE.search, (word.strip("\"'"), _deobfuscate_shell_word_for_detection(word))))

    def arguments(start: int) -> str:
        segment = _shell_command_segment(command, start)
        # shlex takes the quotes in the body of a `"$(cat <<'EOF'` argument for the shell's: the body is read as is.
        substituted, body = _SUBSTITUTED_HEREDOC_RE.search(segment), ""
        if substituted:
            segment, body = segment[:substituted.start()].rstrip("\"'"), " " + segment[substituted.end():]
        # The backslash of a continued line may end the segment. Without tokens the script starts at the first quote.
        tokens = _shell_segment_tokens(segment, 0) or _shell_segment_tokens(segment.rstrip("\\"), 0)
        return (" ".join(tokens[1:]) if tokens else re.split("[\"']", segment, maxsplit=1)[-1]) + body

    # Text that `cat` only writes out is no command.
    command = mask_heredoc_bodies_for_shell_scan(command, code_consumers=False)
    previous, previous_word = 0, ""
    for start, _, word in _iter_shell_command_word_spans(command):
        if is_powershell(word):
            script = arguments(start)
            if not _FILE_OPTION_RE.match(script):
                yield script
            if previous_word in ("echo", "printf") and re.search(r"(?<!\|)\|&?\s*$", command[previous:start]):
                yield arguments(previous)
        previous, previous_word = start, word
    for unit, body in iter_heredoc_bodies(command):
        operators = _scan_heredoc_command_unit(unit, 0)[3]
        pipeline_end = next((index for index, operator in operators if operator not in ("|", "|&")), len(unit))
        if any(start < pipeline_end and is_powershell(word) for start, _, word in _iter_shell_command_word_spans(unit)):
            yield body


def powershell_deletes_split_list(command: str) -> bool:
    """:func:`deletes_over_split_list` for each PowerShell command on the shell line *command*."""
    return bool(re.search(r"(?i)powershell|pwsh", command)) and any(map(deletes_over_split_list, _powershell_scripts(command)))
