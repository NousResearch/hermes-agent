"""Quote-aware pipeline/sequence splitting for agent.redact's command classifiers (moved from agent.redact)."""

import re

# ``<<EOF`` / ``<<-'EOF'`` / ``<<\EOF`` (not the ``<<<`` here-string): the lines up to ``EOF`` are input text, not commands.
_HEREDOC_RE = re.compile(r"(?<!<)<<-?[ \t]*\\?(['\"]?)([\w.-]+)\1")


# What may stand before a command word: shell keywords, group openers, ``NAME=value`` assignments (the value
# as whole words: ``OUT=$(sudo cat x)`` is no ``cat``).
_COMMAND_PREFIX_RE = re.compile(r"^(?:(?:if|then|do|else|elif|while|until|time|!|\{)\s+|\(\s*|[A-Za-z_]\w*=(?:\$\([^()]*\)|`[^`]*`|'[^']*'|\"[^\"]*\"|[^\s'\"`()])*\s+)+")


# The end of a ``( ... )`` group: only redirections or the end of the command follow the closing ``)``.
_GROUP_END_RE = re.compile(r"$|[|;&\n#]|\d*[<>]")
# ``$((1<<n))`` and ``let x=1<<n`` shift a number, they open no here-document.
_ARITHMETIC_RE = re.compile(r"^\s*let\s|\$\(\((?!.*\)\))", re.DOTALL)
_STATEMENT_END_RE = re.compile(r"&&|\|\||;|(?<![<>])&(?!>)")
_SHELL_WORD_RE = re.compile(r"""(?:^|[\s/'"(])(?:(?:ba|z|da|k|a|fi)?sh|ssh|su|sudo\s+(?:-u\s*\S+\s+)?-[is])(?=[\s'")]|$)""")
_MAX_NESTED_SCRIPTS = 3


def _command_segments(command: str, *, lines: bool, shell_heredocs: bool = True) -> list[str]:
    """Pipeline/sequence segments, split only on unquoted ``| ; &`` (with ``lines``: and newlines) so an
    ``awk '{print $1; print $2}'`` program or ``grep 'foo|bar'`` pattern stays one
    segment. Backslash is not an escape (Windows ``C:\\Users\\...``), except before a quote or a
    parenthesis with ``lines`` (``_escapes_next``)."""
    return [seg for _, seg in _piped_command_segments(command, lines=lines, shell_heredocs=shell_heredocs)]


def _feeds_a_shell(line: str, at: int) -> bool:
    """True when the here-document opened at ``at`` in ``line`` is input of a shell (``ssh host <<EOF``,
    ``sudo sh <<EOF``, ``cat <<EOF | bash``): a shell is named in the pipeline that holds it."""
    pipeline = _STATEMENT_END_RE.split(line[:at])[-1] + " " + _STATEMENT_END_RE.split(line[at:])[0]
    return bool(_SHELL_WORD_RE.search(pipeline))


def _after_heredocs(command: str, line_start: int, newline: int, opened: list[tuple[int, str]], nested: int) -> tuple[int, list[str]]:
    """Where the commands go on after the line that ends at ``newline``: past the bodies of the here-documents
    ``opened`` on it. A body can hold anything (an apostrophe, a line that reads like a command); one that
    feeds a shell is a script, returned to be read on its own."""
    end, scripts = newline, []
    for at, word in opened:
        closing = re.compile(r"\n\t*" + re.escape(word) + r"[ \t]*(?=\n|$)").search(command, end)
        if not closing:  # no such line: that ``<<`` opened no here-document
            return newline, []
        if _feeds_a_shell(command[line_start:newline], at - line_start):
            if nested == _MAX_NESTED_SCRIPTS:  # read in place
                return newline, []
            scripts.append(command[end:closing.start()])
        end = closing.end()
    return end, scripts


def _escapes_next(command: str, pos: int, quote: str | None) -> bool:
    """True when the backslash before ``pos`` makes the character there an ordinary one. Inside double quotes
    ``\\"`` does so only when a later quote can still close them (``"C:\\dir\\"`` ends at its last one)."""
    after = command[pos:pos + 1]
    if quote == '"' and after == '"':
        return command.find('"', pos + 1) > 0
    return after == "\\" if quote else after in ("\\", "'", '"', "(", ")")


def _after_closing_run(command: str, pos: int) -> int:
    while command[pos:pos + 1] in (" ", "\t", ")"):
        pos += 1
    return pos


def _piped_command_segments(command: str, *, lines: bool = True, nested: int = 0,
                            shell_heredocs: bool = True) -> list[tuple[bool, str]]:
    """``_command_segments`` with, per segment, whether a pipe (``|`` or ``|&``) feeds its stdin or it stands in
    a here-document's script; a reader there does not count as printing a file. ``nested`` counts the shells whose
    here-document ``command`` is."""
    segments: list[tuple[bool, str]] = []
    buf: list[str] = []
    quote: str | None = None
    piped = False
    separators = ""  # the unquoted ``| ; &`` / newline run since the last segment's text
    pos = line_start = 0
    parens = 0  # the unquoted ``(`` of this segment still open: ``$(...)``, ``<(...)``
    heredocs: list[tuple[int, str]] = []

    def _flush() -> None:
        nonlocal parens
        parens = 0
        seg = "".join(buf).strip()
        if lines:  # the command itself: ``then ps eww``, ``LANG=C cat app.py``, ``(cd /srv && cat app.py)``
            seg = _COMMAND_PREFIX_RE.sub("", seg)
        if seg:
            segments.append((piped, seg))
        buf.clear()

    while pos < len(command):
        ch = command[pos]
        pos += 1
        if ch == "\\" and lines and quote != "'" and _escapes_next(command, pos, quote):
            buf.append(command[pos - 1:pos + 1])
            pos += 1
            continue
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch == "\n" and lines:
            if buf and buf[-1] == "\\":  # a continued line
                buf.pop()
                continue
            end, scripts = _after_heredocs(command, line_start, pos - 1, heredocs, nested)
            for script in scripts if shell_heredocs else ():
                segments += [(True, seg) for _, seg in _piped_command_segments(script, nested=nested + 1)]
            heredocs.clear()
            pos = line_start = end + 1
            if not separators:  # after ``|`` the pipeline goes on in the next line
                _flush()
                separators = "\n"
            continue
        if ch == "#" and lines and (not buf or buf[-1].isspace()):  # a comment: its apostrophe opens no quote
            end = command.find("\n", pos)
            pos = len(command) if end < 0 else end
            continue
        # ``&>file`` and ``2>&1`` redirect a stream; they end no command. (Without ``lines`` they do, as ever.)
        redirect = ch == "&" and lines and (command[pos:pos + 1] == ">" or bool(buf) and buf[-1] in "<>")
        if ch in "|;&" and not redirect:
            _flush()
            separators += ch
            continue
        if separators and not ch.isspace():
            piped, separators = separators in ("|", "|&"), ""
        if ch in "'\"":
            quote = ch
        elif ch == "<" and lines and (opener := _HEREDOC_RE.match(command, pos - 1)):
            if not _ARITHMETIC_RE.search("".join(buf)):
                heredocs.append((pos - 1, opener[2]))
        elif ch == "(" and lines:
            if not parens and (not buf or buf[-1].isspace()) and not _COMMAND_PREFIX_RE.sub("", "".join(buf).lstrip()):
                continue  # opens a group, whose first command follows
            parens += 1
        elif ch == ")" and parens:
            parens -= 1
        elif ch == ")" and lines:
            pos = _after_closing_run(command, pos)
            if not _GROUP_END_RE.match(command, pos):  # ``start) ps eww``, ``$(cd x; ls) y``
                _flush()
                continue
            ch = " "  # the end of a group is no part of its last command's words
        buf.append(ch)
    _flush()
    return segments
