"""Quote-aware pipeline/sequence splitting for agent.redact's command classifiers (moved from agent.redact)."""

import re

# ``<<EOF`` / ``<<-'EOF'`` / ``<<\EOF`` (not the ``<<<`` here-string): the lines up to ``EOF`` are input text, not commands.
_HEREDOC_RE = re.compile(r"(?<!<)<<-?[ \t]*\\?(['\"]?)([\w.-]+)\1")


# What may stand before a command word: shell keywords, group openers, ``NAME=value`` assignments (the value
# as whole words: ``OUT=$(sudo cat x)`` is no ``cat``).
_COMMAND_PREFIX_RE = re.compile(r"^(?:(?:if|then|do|else|elif|while|until|time|!|\{)\s+|\(\s*|[A-Za-z_]\w*=(?:\$\([^()]*\)|`[^`]*`|'[^']*'|\"[^\"]*\"|[^\s'\"`()])*\s+)+")


def _command_segments(command: str, *, lines: bool) -> list[str]:
    """Pipeline/sequence segments, split only on unquoted ``| ; &`` (with ``lines``: and newlines) so an
    ``awk '{print $1; print $2}'`` program or ``grep 'foo|bar'`` pattern stays one
    segment. Backslash is not an escape (Windows ``C:\\Users\\...``)."""
    return [seg for _, seg in _piped_command_segments(command, lines=lines)]


def _heredoc_end(command: str, line_start: int, newline: int) -> int:
    """Where the commands go on after the line that ends at ``newline``: past the bodies of the here-documents
    it opens. A body can hold anything (an apostrophe, a line that reads like a command)."""
    end = newline
    for _, word in _HEREDOC_RE.findall(command[line_start:newline]):
        closing = re.compile(r"\n\t*" + re.escape(word) + r"[ \t]*(?=\n|$)").search(command, end)
        if not closing:  # no such line: that ``<<`` opened no here-document
            return newline
        end = closing.end()
    return end


def _piped_command_segments(command: str, *, lines: bool = True) -> list[tuple[bool, str]]:
    """``_command_segments`` with, per segment, whether a pipe (``|`` or ``|&``) feeds its stdin."""
    segments: list[tuple[bool, str]] = []
    buf: list[str] = []
    quote: str | None = None
    piped = False
    separators = ""  # the unquoted ``| ; &`` / newline run since the last segment's text
    pos = line_start = 0

    def _flush() -> None:
        seg = "".join(buf).strip()
        if lines:  # the command itself: ``then ps eww``, ``LANG=C cat app.py``, ``(cd /srv && cat app.py)``
            seg = _COMMAND_PREFIX_RE.sub("", seg)
            while seg.endswith(")") and seg.count(")") > seg.count("("):  # the end of a subshell, not of a ``$(...)``
                seg = seg[:-1].rstrip()
        if seg:
            segments.append((piped, seg))
        buf.clear()

    while pos < len(command):
        ch = command[pos]
        pos += 1
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch == "\n" and lines:
            if buf and buf[-1] == "\\":  # a continued line
                buf.pop()
                continue
            pos = line_start = _heredoc_end(command, line_start, pos - 1) + 1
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
        buf.append(ch)
    _flush()
    return segments
