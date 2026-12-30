"""A PowerShell delete next to a list whose joined paths fall apart (#147373).

PowerShell's comma binds tighter than ``+``: ``'a', $env:X + '\b'`` is the list ``a``, ``$env:X``, ``\b``, so a delete
over it removes all of ``$env:X``. ``('a', ($env:X + '\b'))`` is one path per item. A reviewer model reads the first as
the second, so the description is in ``SMART_MANUAL_ONLY_DESCRIPTIONS``: a person decides, one command at a time.
"""

import re
from dataclasses import dataclass
from itertools import pairwise

from approval.detection.powershell_options import _PS_NO_VALUE_SWITCH, _PS_VALUE_OPTION, _ps_prefixes
from approval.detection.shell_heredoc import _replace_ranges, iter_heredoc_pipelines, mask_heredoc_bodies_for_shell_scan

PS_SPLIT_LIST_DELETE_DESCRIPTION = "PowerShell delete over a list that splits joined paths into their parent folders"

_DELETE_VERB_RE = re.compile(r"(?i)(?<![\w-])(?:remove-item|rmdir|erase|del|rd|ri|rm)(?![\w-])")
# The word reader keeps the newline of a continued line. `@pwsh` is a makefile's or a batch file's, `$PWSH` a variable.
_POWERSHELL_WORD_RE = re.compile(r"(?i)(?:^[@$]?|[\\/\n])(?:powershell|pwsh)(?:\.exe)?$")
_VALUE_OPTION = rf"[-/]{{1,2}}(?:{_PS_VALUE_OPTION}|version)"
_VALUE_OPTION_RE = re.compile(rf"(?i){_VALUE_OPTION}")
_OPTIONS = rf"(?:\s*(?:[-/]{{1,2}}(?:{_PS_NO_VALUE_SWITCH})(?!\S)|{_VALUE_OPTION}\s+\S+))*+\s*+"
_STDIN_NAME = r"(?:-|/dev/stdin)(?!\S)"
# `-File x.ps1 ...` or `x.ps1 ...` after PowerShell's own options: what follows are that script's arguments, not code.
_FILE_OPTION_RE = re.compile(
    rf"(?i){_OPTIONS}(?:[-/]{{1,2}}(?:{_ps_prefixes(('file', 1))})\s++(?!{_STDIN_NAME})|[^\s-]\S*\.ps1\s[^;|&\n]*\Z)")
# The script is standard input: `-Command -`, `-File -`, or nothing but options. Redirections may follow.
_STDIN_SCRIPT_RE = re.compile(rf"(?i)(?:{_OPTIONS}|(?s:.*)(?<!\S){_STDIN_NAME}\s*+)(?:\d*+\s*+[<>]|&\s*>|\Z)")
# `cat > file` whose output reaches nothing else on the line. All its words and redirections are read, since the shell
# follows the last redirection: one to a file is allowed, beside stderr's. Any other one (`> >(command)`, `3> file`,
# `> /dev/stdout`) and any substitution leave the body visible.
_CAT_BLANK = r"(?:\s|\\\n)"
_CAT_WORD = r"""(?:[^\s"'\\`#;&|<>(){}$]|\\[^\n]|'[^']*'|"(?:[^"\\`$]|\\.|\$(?![({])|\$\{\w+\})*"|\$(?!["'({])|\$\{\w+\})++"""
_CAT_WORDS = (rf"(?:{_CAT_BLANK}|<<-?{_CAT_BLANK}*{_CAT_WORD}|2>(?:&1|>?{_CAT_BLANK}*{_CAT_WORD})"
              rf"|(?!\d+[<>]){_CAT_WORD})*+")
_CAT_TO_FILE_RE = re.compile(
    rf"\s*(?:(?:then|do|else)\s+|[({{]\s*)*cat(?=\s){_CAT_WORDS}1?>>?{_CAT_BLANK}*+(?![\"']?/+(?:dev|proc)/){_CAT_WORD}"
    rf"{_CAT_WORDS}[\s)]*(?:\||(?<=[\s)])#|\Z)")
# What `printf` and `echo -e` make of an escape. A tab or `\r` only has to end the word in front of it.
_PRINTED_ESCAPE_RE = re.compile(r"\\(?:(?P<newline>n|0?12|x0[aA])|(?P<blank>[rt])|\\)")
_ECHO_ESCAPES_RE = re.compile(r"(?:-[neE]+\s+)*-[nE]*e")
_SUBSTITUTED_HEREDOC_RE = re.compile(r"\$\(\s*cat\s*<<[^\n]*\n")
# PowerShell tokens. An unclosed comment or here-string runs to the end, as in PowerShell. The shell may have left the
# backslash of `\$` and "\`" in place.
_TOKEN_RE = re.compile(r"""
    (?P<string>@'[^\S\n]*\n(?s:.*?)(?:\n'@|\Z) | '[^']*+(?:''[^']*+)*')
    | (?P<quote>@"[^\S\n]*(?=\n) | ")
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
# The text of an expandable string, by its opening quote, up to the closing one or to a `$(`, whose content is code.
# "`\$(" is an escaped "$(" with the shell's backslash still in it.
_STRING_TEXT_RES = {
    '"': re.compile(r"""(?:[^"`$]++|`(?:\\\$|(?s:.))?|""|\$(?!\())*+(?:(?P<closed>")|\$\(|\Z)"""),
    '@"': re.compile(r"""(?:[^\n`$]++|`(?:\\\$|.)?|\n(?!"@)|\$(?!\())*+(?:(?P<closed>\n"@)|\$\(|\Z)"""),
}
_NO_ITEM, _ITEM_EXPECTED, _IN_ITEM, _AFTER_ITEM = range(4)


@dataclass(slots=True)
class _Bracket:
    """What is known about the innermost open bracket or expandable string (or the top level) of a script."""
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
    brackets, previous, position = [_Bracket()], "", 0
    while position < len(script):
        current = brackets[-1]
        if current.opener in _STRING_TEXT_RES:
            string_text = next(_STRING_TEXT_RES[current.opener].finditer(script, position))
            position = string_text.end()
            if string_text["closed"]:
                brackets.pop()
                previous = "string"
            else:
                brackets.append(_Bracket("("))
            continue
        token = next(_TOKEN_RE.finditer(script, position))
        kind, text, position = token.lastgroup or "word", token[0], token.end()
        if kind == "operator" and previous == "word" and text in ("-f", "-F"):
            kind = "word"  # `rm -r -f a, b`: a flag, there is no value in front of it to format
        previous = previous if kind == "blank" else kind
        if kind == "plus" and current.item in (_IN_ITEM, _AFTER_ITEM):
            return True
        if kind in ("open", "quote"):
            opener = text.rstrip() if kind == "quote" else text[-1]
            in_item = opener != "{" and current.item in (_ITEM_EXPECTED, _IN_ITEM)
            current.item = _IN_ITEM if in_item else _NO_ITEM
            brackets.append(_Bracket(opener, arguments=opener == "[" or (opener == "(" and token["call"] is not None)))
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

    def arguments(command: str, start: int, separator: str = " ") -> str:
        segment = _shell_command_segment(command, start)
        # shlex takes the quotes in the body of a `"$(cat <<'EOF'` argument for the shell's: the body is read as is.
        substituted, body = _SUBSTITUTED_HEREDOC_RE.search(segment), ""
        if substituted:
            segment, body = segment[:substituted.start()].rstrip("\"'"), " " + segment[substituted.end():]
        # The backslash of a continued line may end the segment. Without tokens the script starts at the first quote.
        tokens = _shell_segment_tokens(segment, 0) or _shell_segment_tokens(segment.rstrip("\\"), 0)
        if not tokens:
            return re.split("[\"']", segment, maxsplit=1)[-1] + body
        # An option's value stays one word (`-wd "C:\\my dir"`).
        return separator.join(re.sub(r"\s", "_", word) if _VALUE_OPTION_RE.fullmatch(before) else word
                              for before, word in pairwise(tokens)) + body

    def reads_script_from_stdin(script: str) -> bool:
        return not _FILE_OPTION_RE.match(script) and bool(_STDIN_SCRIPT_RE.match(script))

    # Text that `cat` only writes out is no command.
    command, texts = mask_heredoc_bodies_for_shell_scan(command, code_consumers=False), []
    for pipeline, body_start, body_end, quoted in iter_heredoc_pipelines(command):
        if quoted and _CAT_TO_FILE_RE.match(pipeline):
            texts.append((body_start, body_end))
        elif any(is_powershell(word) and reads_script_from_stdin(arguments(pipeline, start))
                 for start, _, word in _iter_shell_command_word_spans(pipeline)):
            yield command[body_start:body_end]
    command = _replace_ranges(command, texts, keep_newlines=False)
    previous, previous_word = 0, ""
    for start, _, word in _iter_shell_command_word_spans(command):
        if is_powershell(word):
            script = arguments(command, start)
            if not _FILE_OPTION_RE.match(script):
                yield script
            if (previous_word in ("echo", "printf") and re.search(r"(?<!\|)\|&?\s*$", command[previous:start])
                    and reads_script_from_stdin(script)):
                yield (text := arguments(command, previous))
                # Also as printed: `'%s\n'` puts each operand on its own line. `printf` keeps the escapes in a `%s` operand
                # and this reading does not, so it only adds to the first one.
                if previous_word == "printf" or _ECHO_ESCAPES_RE.match(text):
                    text = arguments(command, previous, "\n") if previous_word == "printf" else text
                    yield _PRINTED_ESCAPE_RE.sub(lambda m: "\n" if m["newline"] else " " if m["blank"] else "\\", text)
        previous, previous_word = start, word


def powershell_deletes_split_list(command: str) -> bool:
    """:func:`deletes_over_split_list` for each PowerShell command on the shell line *command*."""
    return bool(re.search(r"(?i)powershell|pwsh", command)) and any(map(deletes_over_split_list, _powershell_scripts(command)))
